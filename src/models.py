"""The final matched nine-candidate budget; fixed settings from the executed study."""
import warnings
import torch
torch.set_num_threads(4)
import numpy as np
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from benchmark_models import NeuralModel
from expanded_models import GroupedMasker
SEED = 20261128
FAMILIES = ["catboost", "lightgbm", "xgboost", "neural"]

def candidates():
    """Return nine unfitted candidate specifications.

    Each dictionary names its model family and preprocessing mode. The budget is
    one logistic model, six boosting models, and plain/masking neural networks.
    Settings are fixed to the executed matched feature comparison.
    """
    # Reference linear model: imputed values plus explicit missingness indicators.
    specs=[{"name":"logistic","family":"linear","mode":"combined",
            "estimator":LogisticRegression(C=1.,max_iter=1000)}]
    # Two complexity settings per boosting family keep the search budget matched across designs.
    for family in FAMILIES[:3]:
        for depth in (3,5):
            if family=="catboost":
                estimator=CatBoostClassifier(
                    iterations=400,depth=depth,learning_rate=.05,l2_leaf_reg=10,
                    random_seed=SEED,thread_count=4,verbose=False,allow_writing_files=False)
            elif family=="lightgbm":
                estimator=LGBMClassifier(
                    n_estimators=400,num_leaves=2**depth-1,learning_rate=.05,
                    reg_lambda=10,min_child_samples=100,n_jobs=4,random_state=SEED,verbosity=-1)
            else:
                estimator=XGBClassifier(
                    n_estimators=400,max_depth=depth,learning_rate=.05,reg_lambda=10,
                    min_child_weight=20,subsample=.8,colsample_bytree=.8,tree_method="hist",
                    n_jobs=4,random_state=SEED,eval_metric="logloss")
            specs.append({"name":f"{family}_depth{depth}","family":family,
                          "mode":"native","estimator":estimator})
    # The paired neural candidates isolate the effect of training-time laboratory masking.
    for augment in (False,True):
        specs.append({"name":"masking_neural" if augment else "plain_neural",
                      "family":"neural","mode":"combined",
                      "neural":{"widths":[64,32,16],"augment":augment,"max_epochs":40}})
    return specs

def fit(spec,prep,x,y,schema):
    """Fit one candidate using a preprocessor already fitted on training rows.

    x is a raw (patients, features) matrix; y is the binary death label. schema
    maps lab groups for neural masking. Return the fitted estimator. This
    function must never fit a transform or model on held-out scoring rows.
    """
    values=prep.transform(x,spec["mode"])
    if "neural" in spec:
        masker=GroupedMasker(prep,schema) if spec["neural"]["augment"] else None
        return NeuralModel(preprocessor=prep,masker=masker,**spec["neural"]).fit(values,y)
    # Clone the candidate so fitting one split cannot mutate the specification reused in another.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model=clone(spec["estimator"]).fit(values,y)
    if caught:
        raise RuntimeError(f"{spec['name']} training warnings: "
                           +" | ".join(str(w.message) for w in caught))
    return model

def probability(model,prep,spec,x):
    """Return one death probability per raw input row.

    Reuse the fitted training preprocessor and the candidate preprocessing mode.
    Reject nonfinite/out-of-range predictions instead of silently repairing them.
    """
    p=model.predict_proba(prep.transform(x,spec["mode"]))[:,1]
    assert np.isfinite(p).all() and ((p>=0)&(p<=1)).all()
    return p
