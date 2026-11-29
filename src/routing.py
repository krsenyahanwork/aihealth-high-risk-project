"""Availability gate and training-only alert allocation used by the final tool."""
import numpy as np


def covered_threshold(scores, budget):
    """Choose a score-only threshold that fits the remaining covered alert slots.

    scores are training-OOF risks for patients with eligible vitals; budget is
    an integer slot count. Boundary ties are excluded as a group when necessary.
    Return a scalar threshold; an empty zero-budget group returns infinity.
    """
    scores = np.asarray(scores)
    if not len(scores):
        if budget != 0:
            raise ValueError('Nonzero covered budget with no covered patients.')
        return float('inf')
    if budget <= 0:
        return float(np.nextafter(scores.max(), np.inf))
    if budget >= len(scores):
        return float(np.nextafter(scores.min(), -np.inf))
    threshold = float(np.sort(scores)[-budget])
    # A score tie can overfill the budget; move just above the tie instead of splitting patients arbitrarily.
    if (scores >= threshold).sum() > budget:
        threshold = float(np.nextafter(threshold, np.inf))
    return threshold


def fit_thresholds(context_oof, vitals_oof, covered, alert_fraction=.10):
    """Fit global and protected routing thresholds from training OOF risks.

    context_oof and vitals_oof must align with the boolean covered vector. Keep
    the context threshold for uncovered patients, reserve their alerts, and
    allocate remaining training slots to covered patients. Return thresholds
    and the total budget; raise if fallback preservation is infeasible.
    """
    covered = np.asarray(covered, bool)
    routed = np.where(covered, vitals_oof, context_oof)
    context_tau = float(np.quantile(context_oof, 1-alert_fraction))
    budget = int(np.ceil(alert_fraction*len(covered)))
    # Reserve all alerts the context model would issue among patients without eligible vitals.
    fallback_flags = int(((context_oof >= context_tau) & ~covered).sum())
    # Only the remaining training alert slots may be assigned to patients with vitals.
    remaining = budget - fallback_flags
    if not 0 <= remaining <= covered.sum():
        raise ValueError('The protected fallback cannot satisfy this training alert budget.')
    return dict(context=context_tau, context_vitals=float(np.quantile(vitals_oof,1-alert_fraction)),
                router_global=float(np.quantile(routed,1-alert_fraction)),
                protected_uncovered=context_tau,
                protected_covered=covered_threshold(vitals_oof[covered],remaining),
                training_budget=budget)


def route(context_probability, vitals_probability, covered, thresholds, protected=True):
    """Return routed probabilities, alert flags, and per-patient thresholds.

    covered is known measurement availability at prediction time. Both policies
    use the same routed scores. protected selects branch-specific thresholds;
    otherwise all rows receive the routed global threshold.
    """
    covered = np.asarray(covered, bool)
    # The gate uses measurement availability, which is known at prediction time.
    risk = np.where(covered, vitals_probability, context_probability)
    # Protected and global routing share risks; only their alert allocation differs.
    threshold = (np.where(covered, thresholds['protected_covered'], thresholds['protected_uncovered'])
                 if protected else np.full(len(risk), thresholds['router_global']))
    return risk, risk >= threshold, threshold
