"""Optional full nested rerun. Writes new artifacts; never changes historical fits.

Five inherited patient outer folds, three stratified inner folds. All transforms,
model choice, averaging membership, and thresholds use outer-training data only.
Earlier project-level exposure to these patients still limits interpretation.
"""
import argparse
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from benchmark_models import Preprocessor
from context_preprocessor import ContextPreprocessor
from expanded_models import mask_labs
from features import load_design, project_root
from models import candidates, fit, probability, FAMILIES, SEED
from evaluation import metrics, selection_score
from routing import fit_thresholds, route


def train_fold(design, fold, directory):
    """Fit and evaluate one complete outer-fold procedure.

    design contains raw x, binary y, patient IDs, inherited fold assignments,
    binary column indices, and a lab-group schema. directory must be new.
    Generate inner OOF predictions for all nine candidates, select a single
    model or family-balanced ensemble, and refit on outer-training rows.
    Save fitted bundles, inner/outer predictions, thresholds, and lab-loss
    metrics. Return the fitted bundle. Saved patient predictions are private.
    """
    directory.mkdir(parents=True, exist_ok=False)
    x,y,subjects = design['x'],design['y'],design['subject_id']
    # Outer held-out patients never participate in preprocessing, selection, or threshold fitting.
    train = np.flatnonzero(design['outer_fold'] != fold)
    held = np.flatnonzero(design['outer_fold'] == fold)
    assert not set(subjects[train]) & set(subjects[held])
    # Stratification keeps the rare death outcome represented in each inner split.
    inner = list(StratifiedKFold(3,shuffle=True,random_state=SEED+fold).split(x[train],y[train]))
    specs = candidates()
    names = [s['name'] for s in specs]
    prep_factory = lambda: ContextPreprocessor(design['binary_columns']) if design['binary_columns'] else Preprocessor()
    oof = np.full((len(train),len(specs)),np.nan)
    for inner_number,(fitting,scoring) in enumerate(inner,1):
        # Refit transforms inside each inner training split to avoid leaking scoring data.
        prep = prep_factory().fit(x[train[fitting]])
        for j,spec in enumerate(specs):
            model = fit(spec,prep,x[train[fitting]],y[train[fitting]],design['schema'])
            oof[scoring,j] = probability(model,prep,spec,x[train[scoring]])
        print(f'Fold {fold}: inner {inner_number}/3 complete',flush=True)
    assert np.isfinite(oof).all()
    score = lambda p: selection_score(y[train],p,[s for _,s in inner])
    rows = [{'name':s['name'],'family':s['family'],**score(oof[:,j])} for j,s in enumerate(specs)]
    # Rank by mean inner AP; lower Brier score breaks an exact AP tie.
    ranked = sorted(rows,key=lambda r:(-r['inner_mean_ap'],r['inner_mean_brier']))
    single = ranked[0]['name']
    # Pick one inner-selected representative per nonlinear family before averaging.
    members = {family:next(r['name'] for r in ranked if r['family']==family) for family in FAMILIES}
    ensemble = oof[:,[names.index(n) for n in members.values()]].mean(axis=1)
    ensemble_score = score(ensemble)
    # Compare the family-balanced average with the best single candidate using inner scores only.
    use_ensemble = (-ensemble_score['inner_mean_ap'],ensemble_score['inner_mean_brier']) < (-ranked[0]['inner_mean_ap'],ranked[0]['inner_mean_brier'])
    selected = 'uniform_ensemble' if use_ensemble else 'tuned_single'
    selection = dict(single=single,members=members,selected_strategy=selected,
                     single_inner_score=ranked[0],ensemble_inner_score=ensemble_score)
    inner_p = dict(tuned_single=oof[:,names.index(single)],uniform_ensemble=ensemble,
                   logistic=oof[:,names.index('logistic')],masking_neural=oof[:,names.index('masking_neural')])
    inner_p['selected_procedure'] = inner_p[selected]
    # The inner-OOF 90th percentile targets roughly 10% training alerts; test workload can differ.
    thresholds = {k:float(np.quantile(p,.9)) for k,p in inner_p.items()}
    # After selection is frozen, refit on all outer-training rows and score the held-out fold.
    prep = prep_factory().fit(x[train])
    models = {}
    for name in dict.fromkeys([single,*members.values(),'logistic','masking_neural']):
        models[name] = fit(specs[names.index(name)],prep,x[train],y[train],design['schema'])
    bundle = dict(preprocessor=prep,models=models,selection=selection,thresholds=thresholds,
                  schema=design['schema'],outer_fold=fold)
    joblib.dump(bundle,directory/'bundle.joblib')
    (directory/'selection.json').write_text(json.dumps(selection,indent=2)+'\n')
    (directory/'thresholds.json').write_text(json.dumps(thresholds,indent=2)+'\n')
    np.savez_compressed(directory/'inner_predictions.npz',subject_id=subjects[train],y=y[train],**inner_p)
    output_rows=[]
    def evaluate(raw,rate,replicate):
        """Score one unmasked or lab-masked held-out feature matrix.

        raw contains only outer-held-out rows. Reuse the fitted models and
        training-derived thresholds for every strategy; append metric rows
        tagged by mask rate and replicate. Return each strategy's probabilities.
        """
        probabilities={n:probability(m,prep,specs[names.index(n)],raw) for n,m in models.items()}
        pred=dict(tuned_single=probabilities[single],
                  uniform_ensemble=np.column_stack([probabilities[n] for n in members.values()]).mean(axis=1),
                  logistic=probabilities['logistic'],masking_neural=probabilities['masking_neural'])
        pred['selected_procedure']=pred[selected]
        for strategy,p in pred.items():
            output_rows.append(dict(outer_fold=fold,strategy=strategy,mask_rate=rate,replicate=replicate,
                                    **metrics(y[held],p,thresholds[strategy])))
        return pred
    original=evaluate(x[held],0.,0)
    np.savez_compressed(directory/'outer_predictions.npz',subject_id=subjects[held],y=y[held],**original)
    for seed in [11,22,33]:
        # Reuse patient/lab draws across removal rates so the stress comparisons are paired.
        draws=np.random.default_rng(seed+1000*fold).random((len(held),20))
        for rate in [.1,.3,.5]:
            evaluate(mask_labs(x[held],design['schema'],draws,rate),rate,seed)
    pd.DataFrame(output_rows).to_csv(directory/'outer_metrics.csv',index=False)
    return bundle


def train_router(designs, fold, output):
    """Evaluate global and protected routing from two newly fitted base runs.

    designs must contain aligned context and full_vitals designs. output holds
    their train_fold artifacts. Reconstruct thresholds from inner OOF risks,
    route the held-out risks by known coverage, verify fallback decisions,
    and save aggregate unmasked router metrics. Neither base is trained only
    on its eventual routing subgroup.
    """
    context,full=designs['context'],designs['full_vitals']
    train=context['outer_fold']!=fold
    held=~train
    coverage=context['any_vital']
    folder=output/'router'/f'fold_{fold:02d}'
    folder.mkdir(parents=True,exist_ok=False)
    source={v:output/v/f'fold_{fold:02d}' for v in designs}
    inner={v:np.load(p/'inner_predictions.npz') for v,p in source.items()}
    outer={v:np.load(p/'outer_predictions.npz') for v,p in source.items()}
    for v in designs:
        assert np.array_equal(inner[v]['subject_id'],context['subject_id'][train])
        assert np.array_equal(outer[v]['subject_id'],context['subject_id'][held])
    # Learn routing thresholds from training OOF predictions, never held-out outcomes.
    thresholds=fit_thresholds(inner['context']['selected_procedure'],inner['full_vitals']['selected_procedure'],coverage[train])
    (folder/'thresholds.json').write_text(json.dumps(thresholds,indent=2)+'\n')
    rows=[]
    for protected in [False,True]:
        p,flag,tau=route(outer['context']['selected_procedure'],outer['full_vitals']['selected_procedure'],coverage[held],thresholds,protected)
        rows.append(dict(strategy='router_protected' if protected else 'router_global',outer_fold=fold,**metrics(context['y'][held],p,tau)))
        if protected:
            assert np.array_equal(flag[~coverage[held]],outer['context']['selected_procedure'][~coverage[held]]>=thresholds['context'])
    pd.DataFrame(rows).to_csv(folder/'outer_metrics.csv',index=False)


def main():
    """Run a fresh optional training job from command-line settings.

    Require a new output folder, load audited local designs, and process only
    the requested inherited outer folds. Later landmarks allow labs only.
    When both hour-24 context/vital bases are requested, also evaluate routing.
    This command never replaces the frozen evidence used by the notebook.
    """
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path)
    parser.add_argument('--output',type=Path,required=True,help='New local private output folder; must not exist.')
    parser.add_argument('--variants',nargs='+',default=['context','full_vitals'],choices=['labs','context','availability','monitoring','full_vitals'])
    parser.add_argument('--hour',type=int,choices=[24,48,72],default=24)
    parser.add_argument('--folds',type=int,nargs='+',default=[1,2,3,4,5],choices=[1,2,3,4,5])
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    designs={v:load_design(v,args.hour,args.root) for v in args.variants}
    (args.output/'run_config.json').write_text(json.dumps(dict(hour=args.hour,variants=args.variants,folds=args.folds,
        seed=SEED,inner_folds=3,outer_folds='Inherited patient assignments',candidate_budget=9,
        purpose='New rerun; does not replace historical evidence'),indent=2)+'\n')
    for fold in args.folds:
        for variant,design in designs.items():
            train_fold(design,fold,args.output/variant/f'fold_{fold:02d}')
        if args.hour==24 and {'context','full_vitals'}<=set(designs):
            train_router({v:designs[v] for v in ['context','full_vitals']},fold,args.output)
    print('New nested run complete. Historical results were not overwritten.')

if __name__=='__main__':
    main()
