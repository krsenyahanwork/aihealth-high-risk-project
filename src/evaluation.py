"""The study's probability metrics, fixed-threshold decisions, and inner-CV scores."""
import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score


def metrics(y, probability, threshold):
    """Evaluate binary outcomes against death probabilities and a fixed threshold.

    y and probability are aligned patient vectors. threshold may be one scalar
    or a patient vector for protected routing. Return probability metrics,
    decision metrics, and integer confusion counts. Both outcome classes are
    expected in the evaluated study groups. AP means average precision.
    """
    y, p = np.asarray(y), np.asarray(probability)
    if not np.isfinite(p).all() or not ((p>=0)&(p<=1)).all():
        raise ValueError('Probabilities must be finite and between zero and one.')
    # Keep threshold decisions separate from ranking metrics such as AP and AUROC.
    flag, positive = p >= threshold, y == 1
    tp,fp,fn,tn = [int(a.sum()) for a in [flag&positive, flag&~positive, ~flag&positive, ~flag&~positive]]
    return dict(patients=len(y), deaths=int(y.sum()),
        average_precision=float(average_precision_score(y,p)), auroc=float(roc_auc_score(y,p)),
        brier=float(brier_score_loss(y,p)), log_loss=float(log_loss(y,p,labels=[0,1])),
        recall=tp/(tp+fn), specificity=tn/(tn+fp), precision=tp/(tp+fp) if tp+fp else 0.,
        f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0., true_positives=tp,false_positives=fp,
        false_negatives=fn,true_negatives=tn,flagged_fraction=float(flag.mean()))


def selection_score(y, p, folds):
    """Average AP and Brier equally across the supplied inner scoring folds.

    y and p refer only to the outer-training population. folds contains local
    row indices. Return ranking criteria used before any outer-fold scoring.
    """
    return dict(inner_mean_ap=float(np.mean([average_precision_score(y[i],p[i]) for i in folds])),
                inner_mean_brier=float(np.mean([brier_score_loss(y[i],p[i]) for i in folds])))
