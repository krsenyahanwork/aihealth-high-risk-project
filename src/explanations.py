"""Constrained explanation packet construction and deterministic response checks.

This module sends no network requests. ChatGPT responses must be collected and
imported explicitly. Field checks cannot detect all prose errors (e.g. R031).
"""
import json
import re
from pathlib import Path
from results import ROOT

REQUIRED={'packet_id','modeled_risk_percent','explanation','supporting_features_used','missing_features'}


def make_packet(packet_id, risk, prediction_hour, missing_features, *, branch=None, flagged=None,
                threshold=None, supporting_factors=None):
    """Create a constrained explanation payload from supplied prediction outputs.

    risk and threshold are probabilities, converted to percent in the packet.
    missing_features lists lab names; optional supporting_factors are already
    computed model attributions. Router packets require a branch/flag/threshold
    and are supported only at hour 24. No network call occurs.
    """
    if not 0 <= risk <= 1 or prediction_hour not in [24,48,72]:
        raise ValueError('Risk must be a probability; landmark must be 24, 48, or 72.')
    if branch is not None and prediction_hour != 24:
        raise ValueError('Protected routing was fitted only at hour 24.')
    # Build an explicit field whitelist instead of passing through an entire clinical record.
    packet=dict(packet_id=packet_id,modeled_risk_percent=round(100*risk,4),
        prediction_hour=prediction_hour,missing_features=list(missing_features),
        supporting_factors=list(supporting_factors or []),
        cohort='Adults alive and hospitalized at this landmark',
        outcome='Recorded subsequent death before discharge from the same admission')
    if branch is not None:
        if flagged is None or threshold is None:
            raise ValueError('Router packets require a flag and threshold.')
        packet.update(mode='protected_router_24h',coverage_branch=branch,
                      flagged=bool(flagged),alert_threshold_percent=100*threshold)
    else:
        packet['mode']='lab_only_landmark'
    return packet


def validate_response(packet, response):
    """Check that an imported response preserves its supplied structured facts.

    Require the expected JSON fields, identical risk/missingness, supported
    feature names, and two to four sentences. Return a check summary or raise
    AssertionError. These checks cannot establish that the prose is accurate.
    """
    assert set(response)==REQUIRED,'Unexpected response fields'
    assert response['packet_id']==packet['packet_id'],'Packet ID changed'
    assert response['modeled_risk_percent']==packet['modeled_risk_percent'],'Risk changed'
    assert response['missing_features']==packet['missing_features'],'Missing-feature list changed'
    used=response['supporting_features_used']
    # Listed explanation features must come from the supplied attribution facts.
    allowed={f['feature'] for f in packet.get('supporting_factors',[])}
    assert len(used)==len(set(used))<=3 and set(used)<=allowed,'Unsupported feature list'
    # Sentence count is a formatting check; semantic mistakes still need review.
    sentences=re.split(r'(?<=[.!?])\s+(?=[A-Z])',response['explanation'].strip())
    assert 2<=len(sentences)<=4,'Expected two to four sentences'
    return dict(packet_id=packet['packet_id'],structured_checks_pass=True,sentences=len(sentences))


def validate_saved_synthetic():
    """Validate the twelve saved synthetic integration responses against their inputs.

    Read only packaged synthetic JSON and return one structured check per packet.
    This does not perform a new author review or regenerate explanations.
    """
    inputs=json.loads((ROOT/'evidence/synthetic_inputs.json').read_text())
    responses=json.loads((ROOT/'evidence/synthetic_responses.json').read_text())['responses']
    assert len(inputs)==len(responses)==12
    return [validate_response(p,r) for p,r in zip(inputs,responses)]
