"""Grouped probability-scale permutation Shapley from the executed lab-only study.

Reference hybrids are artificial. Sampling SE describes Monte Carlo approximation,
not uncertainty in an individual patient's mortality risk. No causal claim follows.
"""
import numpy as np
from models import probability, SEED
from expanded_models import STATS
PERMUTATION_PAIRS=128

def make_reference(preprocessor, schema):
    """Construct an artificial lab profile from fitted training medians.

    Set each lab to two equal observations, zero change, and four-hour recency.
    Return a raw reference vector in schema order; this is not a real patient.
    """
    reference = np.empty(len(schema["names"]))
    reference[0] = preprocessor.median[0]
    for group, last in zip(schema["groups"], schema["last_columns"]):
        value = float(preprocessor.median[last])
        profile = {"last": value, "first": value, "minimum": value, "maximum": value,
                   "change": 0., "count": 2, "hours_since_last_measurement": 4.}
        for index, stat in zip(group, STATS):
            reference[index] = profile[stat]
    return reference

def predict(bundle, x, model_name):
    """Predict the selected ensemble or masking-neural procedure for raw rows.

    bundle supplies fitted models, preprocessing, specifications, and members.
    Average member probabilities equally and return a one-dimensional vector.
    """
    members = bundle["members"] if model_name == "selected_procedure" else ["masking_neural"]
    return np.column_stack([
        probability(bundle["models"][name], bundle["preprocessor"], bundle["specs"][name], x)
        for name in members]).mean(axis=1)

def permutation_attributions(bundle, raw, reference, model_name, pairs=PERMUTATION_PAIRS):
    """Approximate grouped probability-scale Shapley contributions for one case.

    raw and reference follow bundle schema order. Age forms one group and each
    lab forms another. Evaluate permutation/reverse pairs with a fixed seed.
    Return case/reference risks, group contributions, sampling SE, and the
    additivity residual. Sampling SE is not patient-risk uncertainty.
    """
    schema = bundle["schema"]
    groups = [[0], *schema["groups"]]
    n = len(groups)
    rng = np.random.default_rng(SEED)
    orders = []
    for _ in range(pairs):
        order = rng.permutation(n)
        # Pair each random permutation with its reverse to reduce Monte Carlo variability.
        orders.extend([order, order[::-1]])
    states = []
    for order in orders:
        state = 0
        states.append(state)
        for feature in order:
            state |= 1 << int(feature)
            states.append(state)
    # Evaluate repeated feature coalitions once, then reconstruct each permutation path.
    unique, inverse = np.unique(np.array(states, np.int64), return_inverse=True)
    column_group = np.empty(len(raw), dtype=int)
    for feature, columns in enumerate(groups):
        column_group[columns] = feature
    included = ((unique[:, None] >> column_group) & 1).astype(bool)
    # Hybrid rows mix this case with an artificial reference, not another real patient.
    mixed = np.where(included, raw, reference)
    prediction = predict(bundle, mixed, model_name)
    path_predictions = prediction[inverse].reshape(len(orders), n+1)
    per_order = np.empty((len(orders), n))
    for index, order in enumerate(orders):
        per_order[index, order] = np.diff(path_predictions[index])
    paired = per_order.reshape(pairs, 2, n).mean(axis=1)
    contributions = paired.mean(axis=0)
    # This SE concerns attribution sampling, not uncertainty in the mortality probability.
    sampling_se = paired.std(axis=0, ddof=1)/np.sqrt(pairs)
    original = float(predict(bundle, raw[None, :], model_name)[0])
    baseline = float(path_predictions[0, 0])
    residual = original-baseline-contributions.sum()
    # Contributions should add to the predicted-risk difference from the reference.
    assert abs(residual) < 1e-6
    return {
        "probability": original, "reference_probability": baseline,
        "contributions": contributions, "sampling_se": sampling_se,
        "additivity_residual": float(residual), "unique_coalitions": len(unique),
    }
