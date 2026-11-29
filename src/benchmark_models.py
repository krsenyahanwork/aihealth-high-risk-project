"""Reusable train-only transforms and tabular neural network."""
import copy
import numpy as np
import torch
from torch import nn
SEED = 20261128

class Preprocessor:
    """Train-only winsorization, median imputation, scaling, and missingness flags."""

    def fit(self, x):
        # These bounds and all subsequent statistics must be learned from training rows only.
        """Learn clipping, imputation, and scaling statistics from x.

            x contains raw numerical features with NaN for unobserved values. Fit
            separately within each training split; return self for chained calls.
        """
        self.lower = np.nanquantile(x, .005, axis=0)
        self.upper = np.nanquantile(x, .995, axis=0)
        bounded = np.clip(x, self.lower, self.upper)
        self.median = np.nanmedian(bounded, axis=0)
        filled = np.where(np.isnan(bounded), self.median, bounded)
        self.mean = filled.mean(axis=0)
        self.std = filled.std(axis=0)
        self.std[self.std == 0] = 1
        return self

    def transform(self, x, mode="combined"):
        """Convert raw rows using stored training statistics.

            Native mode retains NaN for boosting models. Combined mode concatenates
            standardized values and missingness indicators, excluding an age flag.
            No statistics are learned from these rows.
        """
        bounded = np.clip(x, self.lower, self.upper)
        missing = np.isnan(bounded)
        numeric = (np.where(missing, self.median, bounded) - self.mean) / self.std
        # Tree estimators keep NaN; linear/neural inputs receive imputation and missingness flags.
        if mode == "native":
            return bounded.astype(np.float32)
        if mode == "age":
            return numeric[:, :1].astype(np.float32)
        if mode == "values":
            return numeric.astype(np.float32)
        if mode == "availability":
            return np.column_stack([numeric[:, 0], missing[:, 1:]]).astype(np.float32)
        return np.column_stack([numeric, missing[:, 1:]]).astype(np.float32)

    @property
    def missing_numeric(self):
        """Return each imputed median in the standardized numeric feature space.

            Neural masking uses these values to simulate absent measurements.
        """
        return ((self.median - self.mean) / self.std).astype(np.float32)


class NeuralModel:
    def __init__(self, widths, augment, preprocessor, learning_rate=.001,
                 dropout=.15, weight_decay=.001, max_epochs=60, seed=SEED,
                 max_mask_rate=.5, masker=None):
        """Store architecture, optimization, and augmentation settings.

            preprocessor must already be fitted. masker optionally removes complete
            lab groups, keeping values, counts, and missingness flags consistent.
        """
        self.widths = widths
        self.augment = augment
        self.preprocessor = preprocessor
        self.learning_rate = learning_rate
        self.dropout = dropout
        self.weight_decay = weight_decay
        self.max_epochs = max_epochs
        self.seed = seed
        self.max_mask_rate = max_mask_rate
        self.masker = masker

    def fit(self, x, y, xv=None, yv=None):
        """Train the tabular neural network on transformed float32 inputs.

            y contains binary death labels. Optional xv/yv enable the original
            validation-loss stopping path. The final nested procedure omits those
            arguments and uses its fixed 40-epoch budget. Return the fitted model.
        """
        if (xv is None) != (yv is None):
            raise ValueError("Validation inputs and labels must be supplied together")
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        layers = []
        previous = x.shape[1]
        for width in self.widths:
            layers.extend([nn.Linear(previous, width), nn.ReLU(), nn.Dropout(self.dropout)])
            previous = width
        layers.append(nn.Linear(previous, 1))
        self.network = nn.Sequential(*layers)
        optimizer = torch.optim.AdamW(self.network.parameters(), lr=self.learning_rate,
                                     weight_decay=self.weight_decay)
        # Unweighted binary cross-entropy matches the executed neural-model protocol.
        loss_function = nn.BCEWithLogitsLoss()
        targets = torch.from_numpy(y.astype(np.float32))
        valid = torch.from_numpy(xv) if xv is not None else None
        valid_targets = torch.from_numpy(yv.astype(np.float32)) if yv is not None else None
        best_loss = float("inf")
        stale = 0
        history = []
        missing_numeric = self.preprocessor.missing_numeric
        for epoch in range(1, self.max_epochs + 1):
            self.network.train()
            total = 0.
            for indices in np.array_split(rng.permutation(len(y)), int(np.ceil(len(y)/1024))):
                batch = x[indices].copy()
                # Mask training copies only, leaving the saved feature matrix unchanged.
                if self.augment and getattr(self, "masker", None) is not None:
                    batch = self.masker(batch, rng, self.max_mask_rate)
                elif self.augment:
                    mask = rng.random((len(batch), 10)) < rng.uniform(
                        0, self.max_mask_rate, (len(batch), 1))
                    batch[:, 1:11] = np.where(mask, missing_numeric[1:], batch[:, 1:11])
                    batch[:, 11:21] = np.maximum(batch[:, 11:21], mask)
                optimizer.zero_grad()
                logits = self.network(torch.from_numpy(batch)).squeeze(1)
                loss = loss_function(logits, targets[indices])
                loss.backward()
                optimizer.step()
                total += float(loss.detach()) * len(indices)
            self.network.eval()
            # Nested fits supply no validation set and therefore run the fixed epoch budget.
            if valid is None:
                history.append({"epoch": epoch, "training_loss": total/len(y)})
                continue
            with torch.no_grad():
                validation_loss = float(loss_function(self.network(valid).squeeze(1), valid_targets))
            history.append({"epoch": epoch, "training_loss": total/len(y),
                            "validation_loss": validation_loss})
            if validation_loss < best_loss - .00001:
                best_loss = validation_loss
                best = copy.deepcopy(self.network.state_dict())
                stale = 0
            else:
                stale += 1
            if stale >= 7:
                break
        if valid is not None:
            self.network.load_state_dict(best)
        self.history = history
        return self

    def predict_proba(self, x):
        # Disable dropout and gradients so repeated inference uses the fitted network deterministically.
        """Return a two-column [survival, death] probability matrix.

            x must use the same transformed layout as training. Evaluation mode
            disables dropout; sigmoid converts the final logit to a probability.
        """
        self.network.eval()
        with torch.no_grad():
            values = torch.sigmoid(self.network(torch.from_numpy(x)).squeeze(1)).numpy()
        return np.column_stack([1-values, values])
