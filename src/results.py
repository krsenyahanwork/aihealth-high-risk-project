"""Rebuild reported tables from frozen per-fold evidence, without retraining."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
MEASURES=['average_precision','auroc','brier','precision','recall','f1','flagged_fraction']
LABELS={'original_labs':'10 lab last values','expanded_labs':'20 lab last values',
        'labs':'20 lab summaries','context':'+ Admission context','availability':'+ Vital presence',
        'monitoring':'+ Counts and recency','full_vitals':'+ Full vital summaries',
        'router_global':'Router: global threshold','router_protected':'Router: protected fallback'}
ORDER=list(LABELS)


def read(name):
    """Read a named aggregate evidence CSV from the portable package.
    """
    return pd.read_csv(ROOT/'evidence'/name)


def verify_sources():
    """Verify packaged evidence bytes against recorded original source hashes.

    Return the number of checked source files; a changed source raises an
    assertion so it cannot silently replace the completed-study evidence.
    """
    manifest=json.loads((ROOT/'evidence/source_manifest.json').read_text())
    checked=0
    for name,entry in manifest.items():
        if 'sha256' in entry:
            assert hashlib.sha256((ROOT/'evidence'/name).read_bytes()).hexdigest()==entry['sha256'],name
            checked+=1
    return checked


def rebuild_tables():
    """Recompute report tables from frozen per-fold aggregate evidence.

    Average masking repeats within each fold, then average folds equally.
    Preserve pooled alert counts separately. Verify source hashes and headline
    values, write CSV tables/checks under outputs, and return named DataFrames.
    """
    out=ROOT/'outputs/tables'
    out.mkdir(parents=True,exist_ok=True)
    # Average masking replicates inside each outer fold before averaging folds.
    raw=read('comparison_metrics.csv')
    folded=raw.groupby(['variant','mask_rate','outer_fold'])[MEASURES].mean().reset_index()
    mean=folded.groupby(['variant','mask_rate'])[MEASURES].mean().reset_index()
    sd=folded.groupby(['variant','mask_rate'])[MEASURES].std(ddof=1).reset_index()
    reference=read('comparison_mean.csv')
    actual=mean.set_index(['variant','mask_rate']).sort_index()
    expected=reference.set_index(['variant','mask_rate']).sort_index()
    np.testing.assert_allclose(actual[MEASURES],expected[MEASURES],atol=1e-12,rtol=1e-10)
    lab=read('laboratory_fold_metrics.csv')
    lab=lab[(lab.strategy=='selected_procedure') & (lab.mask_rate==0)]
    labmean=lab.groupby('variant')[MEASURES].mean()
    labsd=lab.groupby('variant')[MEASURES].std(ddof=1)
    primary=mean[mean.mask_rate==0].set_index('variant')[MEASURES].copy()
    primary['ap_fold_sd']=sd[sd.mask_rate==0].set_index('variant').average_precision
    for v in ['original_labs','expanded_labs']:
        primary.loc[v,MEASURES]=labmean.loc[v,MEASURES]
        primary.loc[v,'ap_fold_sd']=labsd.loc[v,'average_precision']
    primary=primary.reindex(ORDER).rename_axis('variant').reset_index()
    primary.insert(1,'model',primary.variant.map(LABELS))
    # Keep subgroup evaluation under the original policy thresholds; do not optimize within groups.
    subgroup=read('subgroup_metrics.csv').groupby(['variant','subgroup'])[MEASURES].mean().reset_index()
    lm=read('landmark_fold_metrics.csv')
    lm=lm[(lm.strategy=='selected_procedure') & (lm.mask_rate==0)]
    landmark=lm.groupby('landmark_hour')[MEASURES].mean().reset_index()
    matched=read('landmark_matched_fold_metrics.csv')
    matched=matched[matched.strategy=='selected_procedure'].groupby('landmark_hour')[MEASURES].mean().reset_index()
    review=json.loads((ROOT/'evidence/author_review_counts.json').read_text())
    review=pd.DataFrame(review['criteria']).T.rename_axis('criterion').reset_index()
    tables=dict(primary_metrics=primary,masking_summary=mean,masking_fold_sd=sd,
                subgroup_metrics=subgroup,alert_burden=read('alert_burden.csv'),
                calibration_deciles=read('calibration_deciles.csv'),landmarks_full=landmark,
                landmarks_matched=matched,landmark_risk_changes=read('landmark_risk_changes.csv'),
                author_review=review,heldout_examples=read('heldout_displayed_results.csv'))
    for name,frame in tables.items():
        frame.to_csv(out/f'{name}.csv',index=False)
    # Rounded headline values must continue to match the report.
    ap=primary.set_index('variant').average_precision
    for v,number in {'original_labs':.2633,'expanded_labs':.3478,'labs':.3721,'context':.3786,
                     'availability':.3860,'monitoring':.4038,'full_vitals':.4309,'router_protected':.4305}.items():
        assert round(float(ap[v]),4)==number,(v,ap[v])
    # Pooled counts are checked separately because averaging per-fold precision is different.
    burden=tables['alert_burden'].query("variant=='router_protected' and subgroup=='all'").iloc[0]
    assert tuple(int(burden[k]) for k in ['patients','deaths','alerts','true_positives','false_positives','false_negatives']) == (167013,4326,17028,3352,13676,974)
    (ROOT/'outputs/result_verification.json').write_text(json.dumps(dict(
        source_hashes_checked=verify_sources(),fold_aggregation_matches_original=True,
        headline_values_match_report=True,protected_alert_counts_match=True,
        calculation='Five outer-fold means; masking repeats averaged within fold; pooled burden retained as counts.'),indent=2)+'\n')
    return tables
