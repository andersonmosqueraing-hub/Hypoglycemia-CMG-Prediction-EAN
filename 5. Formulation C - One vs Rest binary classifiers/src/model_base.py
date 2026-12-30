"""
One-vs-rest formulation: three independent binary models on MiniRocket features.

    model 1: day-only weeks        vs rest
    model 2: night-only weeks      vs rest
    model 3: day-and-night weeks   vs rest

All three share the same base model (single sigmoid unit, L1/L2, Adam,
sample-weighted positives, AUC + val-loss early stopping).

Thresholds: after the full retrain, each model's threshold is set on the
development data at the equal-density point (where the KDEs of the event
and no-event probabilities cross, between their two peaks).

Combined 4-state prediction: margin_k = p_k - threshold_k; the model with the
largest positive margin wins; if no margin is positive -> no event (state 0).
"""

import os
import random

import numpy as np
import pandas as pd
import tensorflow as tf
from scipy.stats import gaussian_kde

from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
)
from sklearn.model_selection import StratifiedShuffleSplit

from src.minirocket_variable import fit, transform


STATES = {1: "day_only", 2: "night_only", 3: "both"}
STATE_NAMES = {0: "no_event", 1: "day_only", 2: "night_only", 3: "both"}


# ============================================================
# TARGETS
# ============================================================

def get_state_targets(sequences):
    """4-state label: 0 none, 1 day only, 2 night only, 3 day and night."""
    return np.array(
        [int(s["Y_day"]) + 2 * int(s["Y_night"]) for s in sequences], dtype=int
    )


# ============================================================
# TRANSFORMER: MiniRocket
# ============================================================

class MiniRocketTransformer:

    def fit(self, sequences, reference_length, seed=42):
        X = np.concatenate(
            [np.asarray(s["X"], dtype=np.float32) for s in sequences]
        ).astype(np.float32)

        L = np.array([s["L"] for s in sequences], dtype=np.int32)

        self.parameters = fit(
            X=X,
            L=L,
            reference_length=reference_length,
            seed=seed
        )
        return self

    def transform(self, sequences):
        X = np.concatenate(
            [np.asarray(s["X"], dtype=np.float32) for s in sequences]
        ).astype(np.float32)

        L = np.array([s["L"] for s in sequences], dtype=np.int32)

        return transform(X=X, L=L, parameters=self.parameters)


# ============================================================
# METRICS
# ============================================================

def safe_binary_auc(y_true, y_prob):
    try:
        return roc_auc_score(y_true, y_prob)
    except ValueError:
        return np.nan


def cohens_d(y_true, y_prob):
    """Separability of the event / no-event probability distributions:
    (mean_pos - mean_neg) / sqrt((var_pos + var_neg) / 2)."""
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    pos, neg = y_prob[y_true == 1], y_prob[y_true == 0]
    if len(pos) < 2 or len(neg) < 2:
        return np.nan
    pooled = np.sqrt((np.var(pos) + np.var(neg)) / 2)
    return float((np.mean(pos) - np.mean(neg)) / pooled) if pooled > 0 else np.nan


def binary_metrics(y_true, y_prob, threshold=0.5):
    y_true = np.asarray(y_true).astype(int)
    y_pred = (np.asarray(y_prob) >= threshold).astype(int)
    return {
        "AUC": safe_binary_auc(y_true, y_prob),
        "Cohen_d": cohens_d(y_true, y_prob),
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "MCC": matthews_corrcoef(y_true, y_pred),
        "Positives": int(y_true.sum()),
    }


# ============================================================
# THRESHOLD: equal-density point between the two peaks
# ============================================================

def equal_density_threshold(y_true, y_prob, grid_size=1001):
    """
    Threshold where the KDE of the event probabilities and the KDE of the
    no-event probabilities cross, searched between the two peaks.
    Falls back to the closest crossing on the whole [0, 1] grid if the
    peaks are not ordered (no-event peak to the right of the event peak).
    """
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    pos, neg = y_prob[y_true == 1], y_prob[y_true == 0]

    if len(pos) < 2 or len(neg) < 2 or np.std(pos) == 0 or np.std(neg) == 0:
        return 0.5

    grid = np.linspace(0, 1, grid_size)
    f_pos = gaussian_kde(pos)(grid)
    f_neg = gaussian_kde(neg)(grid)

    peak_neg, peak_pos = grid[np.argmax(f_neg)], grid[np.argmax(f_pos)]
    diff = np.abs(f_pos - f_neg)

    if peak_neg < peak_pos:
        between = (grid >= peak_neg) & (grid <= peak_pos)
        return float(grid[between][np.argmin(diff[between])])

    return float(grid[np.argmin(diff)])


# ============================================================
# BASE MODEL
# ============================================================

def reset_seeds(seed=42):
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ["TF_DETERMINISTIC_OPS"] = "1"
    os.environ["TF_CUDNN_DETERMINISTIC"] = "1"

    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)

    tf.keras.backend.clear_session()


class BinaryAUCEarlyStopping(tf.keras.callbacks.Callback):
    def __init__(self, validation_data, patience=25, start_from_epoch=50):
        super().__init__()
        self.X_val, self.y_val = validation_data
        self.patience = patience
        self.start_from_epoch = start_from_epoch
        self.best_auc = -1.0
        self.wait = 0
        self.best_weights = None

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}

        y_prob = self.model.predict(self.X_val, verbose=0).reshape(-1)

        try:
            current_auc = roc_auc_score(self.y_val, y_prob)
        except ValueError:
            current_auc = 0.5

        logs["val_auc"] = current_auc

        if epoch < self.start_from_epoch:
            return

        if current_auc > self.best_auc:
            self.best_auc = current_auc
            self.wait = 0
            self.best_weights = self.model.get_weights()
        else:
            self.wait += 1

            if self.wait >= self.patience:
                self.model.stop_training = True

                if self.best_weights is not None:
                    self.model.set_weights(self.best_weights)


def build_binary_state_model(input_dim, l1_penalty, l2_penalty, learning_rate,
                             loss_type="bce", focal_gamma=2.0):
    model = tf.keras.models.Sequential([
        tf.keras.Input(shape=(input_dim,)),
        tf.keras.layers.Dense(
            units=1,
            kernel_regularizer=tf.keras.regularizers.L1L2(l1=l1_penalty, l2=l2_penalty),
            activation="sigmoid"
        )
    ])

    if loss_type == "bce":
        loss_fn = tf.keras.losses.BinaryCrossentropy(from_logits=False)
    elif loss_type == "focal":
        loss_fn = tf.keras.losses.BinaryFocalCrossentropy(gamma=focal_gamma)
    else:
        raise ValueError("loss_type must be 'bce' or 'focal'")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=loss_fn
    )
    return model


class BinaryStateClassifier:
    """
    Binary classifier for one state (one-vs-rest), on MiniRocket features.

    Inside fit, 20% of the training data (stratified on the 4-state label when
    `stratify` is given) is held out for early stopping and the learning-rate
    schedule; the scaler is fitted on the remaining 80%.
    Positives are up-weighted with sample_weight = positive_weight.
    """

    def fit(
        self,
        features,
        y,
        l1_penalty,
        l2_penalty,
        learning_rate,
        loss_type="bce",
        focal_gamma=2.0,
        positive_weight=1.0,
        batch_size=64,
        epochs=1000,
        stratify=None,
        seed=42,
        verbose=0
    ):
        y = np.asarray(y).astype(np.float32)
        stratify = y if stratify is None else np.asarray(stratify)

        # ---------- inner train / validation split ----------
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
        inner_train_idx, inner_val_idx = next(sss.split(features, stratify))

        X_train_raw = features[inner_train_idx]
        X_val_raw = features[inner_val_idx]
        y_train = y[inner_train_idx]
        y_val = y[inner_val_idx]

        # ---------- scale using inner train only ----------
        loc = np.mean(X_train_raw, axis=0)
        scale = np.std(X_train_raw, axis=0, ddof=1)
        scale = np.where(scale == 0, 1.0, scale)

        X_train = (X_train_raw - loc) / scale
        X_val = (X_val_raw - loc) / scale

        # ---------- model ----------
        reset_seeds(seed)

        model = build_binary_state_model(
            input_dim=features.shape[1],
            l1_penalty=l1_penalty,
            l2_penalty=l2_penalty,
            learning_rate=learning_rate,
            loss_type=loss_type,
            focal_gamma=focal_gamma
        )

        callbacks = [
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss", factor=0.5, patience=15, min_lr=1e-6, verbose=0
            ),
            BinaryAUCEarlyStopping(
                validation_data=(X_val, y_val), patience=25, start_from_epoch=50
            ),
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=25, start_from_epoch=50,
                restore_best_weights=True, verbose=0
            ),
        ]

        sample_weight = np.where(y_train == 1, positive_weight, 1.0).astype(np.float32)

        history = model.fit(
            x=X_train,
            y=y_train,
            sample_weight=sample_weight,
            validation_data=(X_val, y_val),
            batch_size=batch_size,
            epochs=epochs,
            shuffle=True,
            callbacks=callbacks,
            verbose=verbose
        )

        self.model = model
        self.history = history
        self.loc = loc
        self.scale = scale
        self.internal_val_auc = safe_binary_auc(
            y_val, model.predict(X_val, verbose=0).reshape(-1)
        )
        return self

    def predict_proba(self, features):
        features = (features - self.loc) / self.scale
        return self.model.predict(features, verbose=0).reshape(-1)


# ============================================================
# MODEL: MiniRocket + three OvR classifiers
# ============================================================

class OvRModel:

    def fit(
        self,
        sequences,
        sequence_length,
        params_day,
        params_night,
        params_both,
        seed=42,
        verbose=0
    ):
        """
        Fits MiniRocket and the three classifiers on `sequences`, then sets
        each model's threshold on the same sequences (equal-density point).
        params_*: keyword arguments for BinaryStateClassifier.fit.
        """
        self.transformer = MiniRocketTransformer().fit(
            sequences, reference_length=sequence_length, seed=seed
        )
        features = self.transformer.transform(sequences)
        state = get_state_targets(sequences)

        params = {1: params_day, 2: params_night, 3: params_both}
        self.models, self.thresholds = {}, {}

        for k in STATES:
            y_k = (state == k).astype(np.float32)
            clf = BinaryStateClassifier().fit(
                features=features,
                y=y_k,
                stratify=state,
                seed=seed,
                verbose=verbose,
                **params[k]
            )
            self.models[k] = clf
            self.thresholds[k] = equal_density_threshold(y_k, clf.predict_proba(features))

        return self

    def predict_proba(self, sequences):
        """(n, 3) probabilities: day only, night only, both."""
        features = self.transformer.transform(sequences)
        return np.column_stack([self.models[k].predict_proba(features) for k in STATES])

    def predict(self, sequences):
        probabilities = self.predict_proba(sequences)
        thresholds = np.array([self.thresholds[k] for k in STATES])
        margins = probabilities - thresholds

        pred_state = np.where(margins.max(axis=1) > 0, margins.argmax(axis=1) + 1, 0)
        true_state = get_state_targets(sequences)

        results = pd.DataFrame({
            "patient": [s["patient"] for s in sequences],
            "start": [s["start"] for s in sequences],
            "end": [s["end"] for s in sequences],
            "true_state": true_state,
            "pred_state": pred_state,
        })
        for j, (k, name) in enumerate(STATES.items()):
            results[f"prob_{name}"] = probabilities[:, j]
            results[f"margin_{name}"] = margins[:, j]
            results[f"pred_{name}"] = (margins[:, j] >= 0).astype(int)
            results[f"threshold_{name}"] = thresholds[j]

        return results

    def evaluate(self, sequences):
        """Full metric set as a pandas Series (see evaluate_predictions)."""
        return evaluate_predictions(self.predict(sequences))


def evaluate_predictions(df):
    """
    Metrics from the DataFrame returned by OvRModel.predict:

    1. Each OvR model on its own state (AUC, Cohen's d, threshold and the
       metrics at that threshold).
    2. Combined 4-state prediction (as in the Softmax formulation).
    3. Event / Day / Night derived from the predicted states
       (as in the Final Model): event = state > 0, day = state in {1, 3},
       night = state in {2, 3}.
    """
    y = df["true_state"].values.astype(int)
    p = df["pred_state"].values.astype(int)
    L = [0, 1, 2, 3]

    m = {}

    # 1. per OvR model
    for k, name in STATES.items():
        thr = float(df[f"threshold_{name}"].iloc[0])
        bm = binary_metrics((y == k).astype(int), df[f"prob_{name}"].values, threshold=thr)
        m[f"{name}_threshold"] = thr
        for metric in ["AUC", "Cohen_d", "Accuracy", "Precision", "Recall", "F1", "MCC"]:
            m[f"{name}_{metric.lower()}"] = bm[metric]

    # 2. combined 4-state
    prec = precision_score(y, p, average=None, labels=L, zero_division=0)
    rec = recall_score(y, p, average=None, labels=L, zero_division=0)
    f1 = f1_score(y, p, average=None, labels=L, zero_division=0)

    m["state_accuracy"] = accuracy_score(y, p)
    m["state_balanced_accuracy"] = balanced_accuracy_score(y, p)
    m["state_macro_precision"] = float(prec.mean())
    m["state_macro_recall"] = float(rec.mean())
    m["state_macro_f1"] = float(f1.mean())
    m["state_mcc"] = matthews_corrcoef(y, p)

    for metric, values in [("precision", prec), ("recall", rec), ("f1", f1)]:
        for k, name in STATE_NAMES.items():
            m[f"{metric}_{name}"] = float(values[k])

    # 3. event / day / night from the predicted states
    groups = {
        "event": (lambda s: s > 0),
        "day": (lambda s: np.isin(s, [1, 3])),
        "night": (lambda s: np.isin(s, [2, 3])),
    }
    for g, rule in groups.items():
        yt, yp = rule(y).astype(int), rule(p).astype(int)
        m[f"{g}_accuracy"] = accuracy_score(yt, yp)
        m[f"{g}_precision"] = precision_score(yt, yp, zero_division=0)
        m[f"{g}_recall"] = recall_score(yt, yp, zero_division=0)
        m[f"{g}_f1"] = f1_score(yt, yp, zero_division=0)
        m[f"{g}_mcc"] = matthews_corrcoef(yt, yp)

    return pd.Series(m)
