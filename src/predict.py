"""Re-run synthetic inference against the existing frozen fold-1 model artifacts.

No retraining, outcomes, patient rows, or ChatGPT requests are involved.
"""
import json
import joblib
import numpy as np
import pandas as pd
from features import project_root, CODE_ROOT, SCHEMA
from models import candidates, probability


def summarize(events,hour):
    """Summarize authored synthetic events that are recorded by the given hour.

    Each event has hour, recorded_hour, and value. Return seven lab summaries;
    unobserved groups have count zero and missing numeric summaries.
    """
    eligible=sorted([e for e in events if 0<=e['hour']<=hour and e['hour']<=e['recorded_hour']<=hour],key=lambda e:(e['hour'],e['recorded_hour']))
    if not eligible:
        return dict(last=None,first=None,minimum=None,maximum=None,change=None,count=0,hours_since_last_measurement=None)
    values=[e['value'] for e in eligible]
    return dict(last=values[-1],first=values[0],minimum=min(values),maximum=max(values),
                change=values[-1]-values[0] if len(values)>1 else None,count=len(values),
                hours_since_last_measurement=hour-eligible[-1]['hour'])


def predict_synthetic(root=None):
    """Recompute all twelve synthetic packet risks using original frozen fold-1 models.

    root optionally names the original local mortality folder. Read model
    artifacts and synthetic timelines, compare risks with saved outputs, and
    return a score table. Write synthetic scores only; no ChatGPT request or
    patient-level input is used.
    """
    root=project_root(root)
    specs={s['name']:s for s in candidates()}
    cases=json.loads((CODE_ROOT/'evidence/synthetic_timelines.json').read_text())
    rows=[]
    labrows={}
    # Each landmark uses its own fitted conditional lab model and training-derived preprocessing.
    for hour in [24,48,72]:
        if hour==24:
            private=root/'.private/feature_comparison/fold_01/expanded_trends'
            public=root/'results/feature_comparison/fold_01/expanded_trends'
        else:
            base=root/'supplements/v2_landmarks_48_72'
            private=base/f'.private/landmark_{hour}h/fold_01'
            public=base/f'results/landmark_{hour}h/fold_01'
        # Recover the frozen inner-selected single model or equal-weight ensemble.
        selection=json.loads((public/'selection.json').read_text())
        members=list(selection['members'].values()) if selection['selected_strategy'] in ['ensemble','uniform_ensemble'] else [selection['single']]
        prep=joblib.load(private/'preprocessor.joblib')
        models={name:joblib.load(private/f'model_{name}.joblib') for name in members}
        for case in cases:
            values={'age':case['age']}
            for lab,events in case['measurements'].items():
                values.update({f'{lab}__{stat}':value for stat,value in summarize(events,hour).items()})
            x=np.array([[np.nan if values[n] is None else values[n] for n in SCHEMA['lab_schema']['names']]],float)
            if hour==24:labrows[case['case_id']]=x[0]
            p=float(np.column_stack([probability(model,prep,specs[name],x) for name,model in models.items()]).mean())
            rows.append(dict(packet_id=f"{case['case_id']}-lab-{hour}h",risk_percent=100*p))
    # Reconstruct the three authored hour-24 routing cases with the same synthetic context/vitals.
    base=root/'supplements/v4_vital_availability_routing'
    public=base/'results/router/fold_01'
    private=base/'.private/router/fold_01'
    selections=json.loads((public/'selection.json').read_text())
    for i,case in enumerate(cases):
        branch='context' if i==0 else 'context_vitals'
        context_spec=dict(gender='F' if i==0 else 'M',admission_type='EW EMER.',admission_location='EMERGENCY ROOM')
        context=np.array([float(context_spec[k]==v) for k,v in (n.split('__',1) for n in SCHEMA['context_names'])])
        vitals=dict(heart_rate=105,sbp=110,dbp=65,map=80,respiratory_rate=24,spo2=95,temperature=37.5) if i==1 else dict(heart_rate=85,sbp=120,dbp=70,map=87,respiratory_rate=18,spo2=97,temperature=37.)
        v=[2. if stat=='count' else 4. if stat=='hours_since_last_measurement' else vitals[name]
           for name,stat in (n.split('__',1) for n in SCHEMA['vital_names'])]
        x=np.concatenate([labrows[case['case_id']],context]+([v] if i else []))[None,:]
        selection=selections[branch]
        members=list(selection['members'].values()) if selection['selected_strategy']=='uniform_ensemble' else [selection['single']]
        prep=joblib.load(private/f'{branch}_preprocessor.joblib')
        p=float(np.column_stack([probability(joblib.load(private/f'{branch}_{name}.joblib'),prep,specs[name],x) for name in members]).mean())
        rows.append(dict(packet_id=f"{case['case_id']}-router-24h",risk_percent=100*p))
    actual=pd.DataFrame(rows)
    expected=pd.DataFrame(json.loads((CODE_ROOT/'evidence/synthetic_prediction_packets.json').read_text()))
    expected=expected.set_index('packet_id').probability_unrounded*100
    # This comparison checks real model inference against the original saved synthetic risks.
    np.testing.assert_allclose(actual.set_index('packet_id').risk_percent.sort_index(),expected.sort_index(),rtol=1e-6,atol=1e-5)
    actual.to_csv(CODE_ROOT/'outputs/synthetic_inference_rerun.csv',index=False)
    return actual
