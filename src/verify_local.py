"""Recalculate final routing metrics from original local prediction caches.

Read-only patient-level access. Only aggregate checks are written to this package.
"""
import json
import numpy as np
import pandas as pd
from features import project_root, CODE_ROOT
from evaluation import metrics
from routing import fit_thresholds, route
from results import rebuild_tables, MEASURES


def verify_local(root=None):
    """Verify the completed router using original private prediction caches.

    root optionally names the original workspace. Match patient ordering,
    reconstruct training thresholds, check protected decisions, and recompute
    fold metrics and pooled counts. Write/return an aggregate verification
    dictionary; patient-level rows are never copied into the package.
    """
    root=project_root(root)
    base=root/'supplements/v4_vital_availability_routing'
    source=np.load(base/'.private/features_24h.npz')
    y=source['y']
    covered=source['any_vital']
    folds=source['outer_fold']
    ids=source['subject_id']
    rows=[]
    burden=np.zeros(4,dtype=int)
    thresholds_verified=0
    for fold in range(1,6):
        train,held=folds!=fold,folds==fold
        cache=np.load(base/f'.private/router/fold_{fold:02d}/outer_predictions.npz')
        inner=np.load(base/f'.private/router/fold_{fold:02d}/inner_routing.npz')
        # Verify alignment before combining labels, probabilities, and coverage flags.
        assert np.array_equal(cache['subject_id'],ids[held])
        assert np.array_equal(cache['y'],y[held])
        assert np.array_equal(inner['subject_id'],ids[train])
        tau=json.loads((base/f'results/router/fold_{fold:02d}/thresholds.json').read_text())
        # Rebuild thresholds from original inner predictions rather than trusting saved cutoffs.
        rebuilt=fit_thresholds(inner['context'],inner['context_vitals'],inner['covered'])
        for key in ['context','context_vitals','router_global','protected_covered','protected_uncovered']:
            np.testing.assert_allclose(rebuilt[key],tau[key],atol=1e-14,rtol=0)
        thresholds_verified+=1
        p,flag,threshold=route(cache['context'],cache['context_vitals'],cache['covered'],tau)
        np.testing.assert_allclose(p,cache['routed'],atol=0,rtol=0)
        assert np.array_equal(flag[~cache['covered']],cache['context'][~cache['covered']]>=tau['context'])
        row=metrics(y[held],p,threshold)
        rows.append(row)
        burden += [row[k] for k in ['true_positives','false_positives','false_negatives','true_negatives']]
    # Compare equal-weight fold means with the published headline procedure.
    mean=pd.DataFrame(rows)[MEASURES].mean()
    reference=rebuild_tables()['primary_metrics'].query("variant=='router_protected'").iloc[0]
    np.testing.assert_allclose(mean.to_numpy(),reference[MEASURES].to_numpy(float),atol=1e-12,rtol=1e-10)
    assert tuple(burden)==(3352,13676,974,149011)
    result=dict(passed=True,patients=len(y),deaths=int(y.sum()),eligible_vitals=int(covered.sum()),
                folds=5,training_threshold_reconstructions=thresholds_verified,
                fallback_decisions_identical=True,fold_mean_metrics=mean.to_dict(),
                pooled_confusion_counts=dict(zip(['tp','fp','fn','tn'],map(int,burden))),
                retraining=False,patient_rows_written=False)
    (CODE_ROOT/'outputs/local_cache_verification.json').write_text(json.dumps(result,indent=2)+'\n')
    return result

if __name__=='__main__':
    print(json.dumps(verify_local(),indent=2))
