"""Preprocess continuous features while preserving binary context/presence columns."""
import numpy as np
from benchmark_models import Preprocessor


class ContextPreprocessor(Preprocessor):
    """Use train-derived continuous clipping with fixed [0, 1] bounds for indicators."""

    def __init__(self, binary_columns):
        """Store raw column positions representing binary categories or presence flags.
        """
        self.binary_columns = np.asarray(binary_columns, int)

    def fit(self, x):
        """Fit training-only transforms while keeping binary clipping bounds at zero/one.

            x is the raw training matrix. All continuous-column statistics are learned
            from these rows. Return self; transform is inherited from Preprocessor.
        """
        super().fit(x)
        # Rare indicator categories must not be clipped away by percentile bounds.
        self.lower[self.binary_columns] = 0.
        self.upper[self.binary_columns] = 1.
        # Recompute imputation and scaling after restoring the binary bounds.
        bounded = np.clip(x, self.lower, self.upper)
        self.median = np.nanmedian(bounded, axis=0)
        filled = np.where(np.isnan(bounded), self.median, bounded)
        self.mean = filled.mean(axis=0)
        self.std = filled.std(axis=0)
        self.std[self.std == 0] = 1.
        assert np.isfinite(self.median).all()
        return self
