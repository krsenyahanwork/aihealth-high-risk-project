"""Timestamp-safe summaries and read-only access to the audited local feature caches."""
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd

CODE_ROOT = Path(__file__).resolve().parents[1]
SCHEMA = json.loads((CODE_ROOT / 'config/feature_schema.json').read_text())


def project_root(path=None):
    """Locate the original local mortality workspace without copying patient data.

    Prefer path, then ASSIGNMENT7_MORTALITY_ROOT, then ancestor discovery. Return
    a Path or raise a clear error if the audited cohort cache is unavailable.
    """
    if path or os.environ.get('ASSIGNMENT7_MORTALITY_ROOT'):
        root = Path(path or os.environ['ASSIGNMENT7_MORTALITY_ROOT']).expanduser().resolve()
        if not (root / '.private/cohort.pkl').exists():
            raise FileNotFoundError('The supplied mortality folder has no audited cohort cache.')
        return root
    for root in CODE_ROOT.parents:
        if (root / '.private/cohort.pkl').exists():
            return root
    raise FileNotFoundError('Set ASSIGNMENT7_MORTALITY_ROOT to the original mortality folder. '
                            'The portable results notebook does not require this cache.')


def eligible_at(cohort, hour):
    """Return adults still alive and hospitalized at the requested admission hour.

    cohort must already contain first observed admissions and parsed timestamps.
    Exclude positive death labels without a death timestamp. Eligibility is
    conditional at the landmark, not a fixed prediction horizon.
    """
    cutoff = cohort.admittime + pd.Timedelta(hours=hour)
    valid_label = ~(cohort.hospital_expire_flag.eq(1) & cohort.deathtime.isna())
    return cohort[valid_label & cohort.age.ge(18) & cohort.dischtime.gt(cutoff)
                  & (cohort.deathtime.isna() | cohort.deathtime.gt(cutoff))].copy()


def summarize_labs(cohort, events, hour):
    """Summarize canonical, unit-audited lab events known by the landmark.

    events require hadm_id, feature, valuenum, charttime, storetime, labevent_id.
    Unit filtering/canonical item selection precedes this function. A missing
    storetime fails the eligibility check. Equal-time duplicates use the last
    storetime/labevent_id, matching the executed extraction.
    """
    members = eligible_at(cohort, hour).set_index('hadm_id', drop=False)
    cutoffs = members.admittime + pd.Timedelta(hours=hour)
    part = events[events.hadm_id.isin(members.index)].copy()
    start, end = part.hadm_id.map(members.admittime), part.hadm_id.map(cutoffs)
    # A measurement is usable only when both its event time and recorded time meet the cutoff.
    part = part[part.charttime.ge(start) & part.charttime.le(end)
                & part.storetime.le(end) & np.isfinite(part.valuenum)]
    part = part.sort_values(['charttime', 'storetime', 'labevent_id'])
    part = part.drop_duplicates(['hadm_id', 'feature', 'charttime'], keep='last')
    summary = part.groupby(['hadm_id', 'feature'], observed=True).agg(
        first=('valuenum', 'first'), last=('valuenum', 'last'),
        minimum=('valuenum', 'min'), maximum=('valuenum', 'max'),
        count=('valuenum', 'size'), last_charttime=('charttime', 'last'))
    # One observation cannot establish change; retain NaN until two measurements exist.
    summary['change'] = (summary['last'] - summary['first']).where(summary['count'].ge(2))
    ends = pd.Series(summary.index.get_level_values('hadm_id').map(cutoffs), index=summary.index)
    summary['hours_since_last_measurement'] = (ends - summary.last_charttime).dt.total_seconds()/3600
    return members, summary


def load_design(variant='full_vitals', hour=24, root=None):
    """Load one audited numerical design and inherited patient folds read-only.

    variant selects labs/context/presence/monitoring/full vital inputs at hour 24.
    Hours 48 and 72 support labs only. Return a dictionary containing x, y,
    subject_id, outer_fold, schema, and binary column positions. Patient data
    remain local; no raw data or cache is written by this function.
    """
    root = project_root(root)
    if hour in (48, 72):
        # Later models were lab-only; reject an unsupported context/vital extension.
        if variant != 'labs':
            raise ValueError('Only lab-only models were studied at hours 48 and 72.')
        base = root / 'supplements/v2_landmarks_48_72'
        with np.load(base / f'.private/features_{hour}h.npz') as data:
            result = {k: data[k] for k in ['x', 'y', 'outer_fold', 'subject_id']}
        result.update(schema=json.loads((base/f'results/schema_{hour}h.json').read_text()),
                      binary_columns=[])
        return result
    if hour != 24:
        raise ValueError('Supported landmarks: 24, 48, 72 hours.')
    with np.load(root/'supplements/v4_vital_availability_routing/.private/features_24h.npz') as data:
        blocks = [data['labs']]
        names = list(SCHEMA['lab_schema']['names'])
        binary = []
        if variant != 'labs':
            binary.extend(range(141, 166))
            blocks.append(data['context'])
            names.extend(SCHEMA['context_names'])
        # Keep monitoring-only designs distinct from designs that also contain vital values.
        if variant in ['availability', 'monitoring', 'full_vitals']:
            key = 'vitals' if variant == 'full_vitals' else variant
            blocks.append(data[key])
            names.extend(SCHEMA['vital_names' if key=='vitals' else key+'_names'])
            if variant != 'full_vitals':
                binary.extend(range(166, 173))
        elif variant not in ['labs', 'context']:
            raise ValueError(f'Unknown design: {variant}')
        result = {k:data[k] for k in ['y', 'outer_fold', 'subject_id', 'any_vital']}
        result['x'] = np.column_stack(blocks)
    result.update(schema={**SCHEMA['lab_schema'], 'names': names}, binary_columns=binary)
    return result
