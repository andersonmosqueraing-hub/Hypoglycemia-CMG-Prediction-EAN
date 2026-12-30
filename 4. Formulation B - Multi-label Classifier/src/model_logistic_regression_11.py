import os
import logging
import random
import json
import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.metrics import (
    f1_score,
    roc_auc_score,
    accuracy_score,
    balanced_accuracy_score,
    matthews_corrcoef,
    precision_score,
    recall_score
)

from sklearn.model_selection import StratifiedShuffleSplit

from src.minirocket_variable import fit, transform


os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
logging.getLogger("tensorflow").setLevel(logging.FATAL)
tf.autograph.set_verbosity(0)


# ============================================================
# TARGET HELPERS: MULTI-LABEL DAY / NIGHT
# ============================================================

def get_multilabel_targets_from_sequences(sequences):
    """
    Returns a 2-column multi-label target matrix:

        column 0 = day_event
        column 1 = night_event

    Mapping:
        [0, 0] = no event
        [1, 0] = day only
        [0, 1] = night only
        [1, 1] = day and night
    """

    targets = []

    for s in sequences:
        if "Y_multilabel" in s:
            y_multi = s["Y_multilabel"]
            day_event = int(y_multi[0])
            night_event = int(y_multi[1])

        elif "Y_day" in s and "Y_night" in s:
            day_event = int(s["Y_day"])
            night_event = int(s["Y_night"])

        elif "day_event_count" in s and "night_event_count" in s:
            day_event = int(s["day_event_count"] > 0)
            night_event = int(s["night_event_count"] > 0)

        else:
            raise ValueError(
                "Sequence is missing multi-label fields. "
                "Expected one of: "
                "('day_event_count', 'night_event_count'), "
                "('Y_day', 'Y_night'), or 'Y_multilabel'."
            )

        targets.append([day_event, night_event])

    return np.array(targets, dtype=np.float32)


def multilabel_to_state(y_multi):
    """
    Converts 2-column multi-label targets/predictions into 4-state labels.

    State mapping:
        0 = no event       [0, 0]
        1 = day only       [1, 0]
        2 = night only     [0, 1]
        3 = day and night  [1, 1]
    """

    y_multi = np.asarray(y_multi).astype(int)

    day = y_multi[:, 0]
    night = y_multi[:, 1]

    state = np.zeros(len(y_multi), dtype=int)

    state[(day == 1) & (night == 0)] = 1
    state[(day == 0) & (night == 1)] = 2
    state[(day == 1) & (night == 1)] = 3

    return state


# ============================================================
# TRANSFORMER: MiniRocket inside the model
# ============================================================

class Transformer:
    """
    Fit MiniRocket on training sequences only.
    Transform train/test sequences using the fitted MiniRocket parameters.
    """

    def fit(self, sequences, reference_length, seed):
        X = np.concatenate(
            [np.asarray(s["X"], dtype=np.float32) for s in sequences]
        ).astype(np.float32)

        L = np.array(
            [s["L"] for s in sequences],
            dtype=np.int32
        )

        self.parameters = fit(
            X=X,
            L=L,
            reference_length=reference_length,
            seed=seed
        )

    def transform(self, sequences):
        X = np.concatenate(
            [np.asarray(s["X"], dtype=np.float32) for s in sequences]
        ).astype(np.float32)

        L = np.array(
            [s["L"] for s in sequences],
            dtype=np.int32
        )

        return transform(
            X=X,
            L=L,
            parameters=self.parameters
        )


# ============================================================
# EARLY STOPPING: Macro AUC on internal validation
# ============================================================

class MultiLabelMacroAUCEarlyStopping(tf.keras.callbacks.Callback):
    """
    Early stopping using macro AUC across the two binary labels:
        day_event
        night_event
    """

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

        y_prob = self.model.predict(self.X_val, verbose=0)

        try:
            current_macro_auc = roc_auc_score(
                self.y_val,
                y_prob,
                average="macro"
            )
        except ValueError:
            current_macro_auc = 0.5

        logs["val_macro_auc"] = current_macro_auc

        if epoch < self.start_from_epoch:
            return

        if current_macro_auc > self.best_auc:
            self.best_auc = current_macro_auc
            self.wait = 0
            self.best_weights = self.model.get_weights()
        else:
            self.wait += 1

            if self.wait >= self.patience:
                self.model.stop_training = True

                print(
                    f"\n>>> [Early Stopping Triggered] "
                    f"Val Multi-label Macro AUC stalled for {self.patience} epochs."
                )

                print(
                    f">>> Restoring best weights with Peak Val Macro AUC: "
                    f"{self.best_auc:.4f}"
                )

                if self.best_weights is not None:
                    self.model.set_weights(self.best_weights)


# ============================================================
# CLASSIFIER: Multi-label day/night logistic model
# ============================================================

class Classifier:
    """
    Multi-label logistic classifier on MiniRocket features.

    Output columns:
        output 0 = P(day_event)
        output 1 = P(night_event)

    Prediction:
        day_event   = P(day_event) >= day_threshold
        night_event = P(night_event) >= night_threshold
    """

    def fit(
        self,
        features,
        targets,
        l1_penalty,
        l2_penalty,
        learning_rate,
        batch_size,
        epochs,
        seed,
        verbose,
        day_threshold=0.5,
        night_threshold=0.5
    ):
        features = features.copy()
        targets = targets.copy().astype(np.float32)

        self.day_threshold = float(day_threshold)
        self.night_threshold = float(night_threshold)

        # ============================================================
        # 1. Stratified internal validation split
        # Stratify using reconstructed 4-state label.
        # ============================================================

        stratify_label = multilabel_to_state(targets)

        sss = StratifiedShuffleSplit(
            n_splits=1,
            test_size=0.2,
            random_state=seed
        )

        inner_train_idx, inner_val_idx = next(
            sss.split(features, stratify_label)
        )

        X_train_raw = features[inner_train_idx]
        X_val_raw = features[inner_val_idx]

        y_train = targets[inner_train_idx]
        y_val = targets[inner_val_idx]

        y_train_state = stratify_label[inner_train_idx]
        y_val_state = stratify_label[inner_val_idx]

        # ============================================================
        # 2. Scale using internal training only
        # ============================================================

        loc = np.mean(X_train_raw, axis=0)
        scale = np.std(X_train_raw, axis=0, ddof=1)
        scale = np.where(scale == 0, 1.0, scale)

        X_train = (X_train_raw - loc) / scale
        X_val = (X_val_raw - loc) / scale

        # ============================================================
        # 3. No oversampling, no class weights for first clean version
        # ============================================================

        set_global_determinism(seed)

        # ============================================================
        # 4. Multi-label logistic model
        # Two sigmoid outputs:
        #   output 0 = day_event
        #   output 1 = night_event
        # ============================================================

        model = tf.keras.models.Sequential([
            tf.keras.layers.Dense(
                units=2,
                kernel_regularizer=tf.keras.regularizers.L1L2(
                    l1=l1_penalty,
                    l2=l2_penalty
                ),
                activation="sigmoid"
            )
        ])

        model.compile(
            optimizer=tf.keras.optimizers.Adam(
                learning_rate=learning_rate
            ),
            loss=tf.keras.losses.BinaryCrossentropy(
                from_logits=False
            )
        )

        lr_scheduler = tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=15,
            min_lr=1e-6,
            verbose=0
        )

        auc_early_stopping = MultiLabelMacroAUCEarlyStopping(
            validation_data=(X_val, y_val),
            patience=25,
            start_from_epoch=50
        )

        loss_early_stopping = tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=25,
            start_from_epoch=50,
            restore_best_weights=True,
            verbose=0
        )

        history = model.fit(
            x=X_train,
            y=y_train,
            validation_data=(X_val, y_val),
            batch_size=batch_size,
            epochs=epochs,
            shuffle=True,
            callbacks=[
                lr_scheduler,
                auc_early_stopping,
                loss_early_stopping
            ],
            verbose=verbose
        )

        # ============================================================
        # 5. Save objects
        # ============================================================

        self.history = history
        self.model = model
        self.loc = loc
        self.scale = scale

        self.inner_train_state_distribution = np.bincount(
            y_train_state,
            minlength=4
        )

        self.inner_val_state_distribution = np.bincount(
            y_val_state,
            minlength=4
        )

        self.inner_train_day_distribution = np.bincount(
            y_train[:, 0].astype(int),
            minlength=2
        )

        self.inner_train_night_distribution = np.bincount(
            y_train[:, 1].astype(int),
            minlength=2
        )

        self.inner_val_day_distribution = np.bincount(
            y_val[:, 0].astype(int),
            minlength=2
        )

        self.inner_val_night_distribution = np.bincount(
            y_val[:, 1].astype(int),
            minlength=2
        )

    def predict(self, features):
        features = (features - self.loc) / self.scale

        probabilities = self.model.predict(
            features,
            verbose=0
        )

        pred_day = (
            probabilities[:, 0] >= self.day_threshold
        ).astype(int)

        pred_night = (
            probabilities[:, 1] >= self.night_threshold
        ).astype(int)

        predictions_multilabel = np.column_stack([
            pred_day,
            pred_night
        ])

        predictions_state = multilabel_to_state(
            predictions_multilabel
        )

        return predictions_multilabel, probabilities, predictions_state


# ============================================================
# MODEL: MiniRocket + Multi-label Classifier
# ============================================================

class Model:
    def fit(
        self,
        sequences,
        sequence_length,
        l1_penalty,
        l2_penalty,
        learning_rate,
        batch_size,
        epochs,
        seed,
        verbose,
        day_threshold=0.5,
        night_threshold=0.5
    ):
        # ============================================================
        # 1. Fit MiniRocket on this fold's training sequences only
        # ============================================================

        transformer = Transformer()

        transformer.fit(
            sequences=sequences,
            reference_length=sequence_length,
            seed=seed
        )

        features = transformer.transform(
            sequences=sequences
        )

        targets = get_multilabel_targets_from_sequences(
            sequences
        )

        # ============================================================
        # 2. Fit multi-label classifier
        # ============================================================

        classifier = Classifier()

        classifier.fit(
            features=features,
            targets=targets,
            l1_penalty=l1_penalty,
            l2_penalty=l2_penalty,
            learning_rate=learning_rate,
            batch_size=batch_size,
            epochs=epochs,
            seed=seed,
            verbose=verbose,
            day_threshold=day_threshold,
            night_threshold=night_threshold
        )

        self.transformer = transformer
        self.classifier = classifier

    def predict(self, sequences):
        features = self.transformer.transform(
            sequences=sequences
        )

        predictions_multilabel, probabilities, predictions_state = self.classifier.predict(
            features
        )

        true_multilabel = get_multilabel_targets_from_sequences(
            sequences
        ).astype(int)

        true_state = multilabel_to_state(
            true_multilabel
        )

        results = pd.DataFrame({
            "patient": [s["patient"] for s in sequences],
            "start": [s["start"] for s in sequences],
            "end": [s["end"] for s in sequences],

            "true_day_event": true_multilabel[:, 0],
            "true_night_event": true_multilabel[:, 1],
            "true_state": true_state,

            "pred_day_event": predictions_multilabel[:, 0],
            "pred_night_event": predictions_multilabel[:, 1],
            "pred_state": predictions_state,

            "prob_day_event": probabilities[:, 0],
            "prob_night_event": probabilities[:, 1],

            "day_threshold": self.classifier.day_threshold,
            "night_threshold": self.classifier.night_threshold
        })

        return results

    def predict_proba(self, sequences):
        features = self.transformer.transform(
            sequences=sequences
        )

        predictions_multilabel, probabilities, predictions_state = self.classifier.predict(
            features
        )

        return predictions_multilabel, probabilities, predictions_state

    def evaluate(self, sequences):
        true_multilabel = get_multilabel_targets_from_sequences(
            sequences
        ).astype(int)

        true_state = multilabel_to_state(
            true_multilabel
        )

        predictions_multilabel, probabilities, predictions_state = self.predict_proba(
            sequences
        )

        # ============================================================
        # Binary head metrics
        # ============================================================

        day_true = true_multilabel[:, 0]
        night_true = true_multilabel[:, 1]

        day_pred = predictions_multilabel[:, 0]
        night_pred = predictions_multilabel[:, 1]

        day_prob = probabilities[:, 0]
        night_prob = probabilities[:, 1]

        try:
            day_auc = roc_auc_score(day_true, day_prob)
        except ValueError:
            day_auc = np.nan

        try:
            night_auc = roc_auc_score(night_true, night_prob)
        except ValueError:
            night_auc = np.nan

        try:
            multilabel_macro_auc = roc_auc_score(
                true_multilabel,
                probabilities,
                average="macro"
            )
        except ValueError:
            multilabel_macro_auc = np.nan

        # ============================================================
        # Reconstructed 4-state metrics
        # ============================================================

        metrics = {
            "day_auc": day_auc,
            "night_auc": night_auc,
            "multilabel_macro_auc": multilabel_macro_auc,

            "day_f1": f1_score(
                day_true,
                day_pred,
                zero_division=0
            ),
            "night_f1": f1_score(
                night_true,
                night_pred,
                zero_division=0
            ),

            "day_precision": precision_score(
                day_true,
                day_pred,
                zero_division=0
            ),
            "night_precision": precision_score(
                night_true,
                night_pred,
                zero_division=0
            ),

            "day_recall": recall_score(
                day_true,
                day_pred,
                zero_division=0
            ),
            "night_recall": recall_score(
                night_true,
                night_pred,
                zero_division=0
            ),

            "state_accuracy": accuracy_score(
                true_state,
                predictions_state
            ),
            "state_balanced_accuracy": balanced_accuracy_score(
                true_state,
                predictions_state
            ),
            "state_macro_f1": f1_score(
                true_state,
                predictions_state,
                average="macro",
                zero_division=0
            ),
            "state_mcc": matthews_corrcoef(
                true_state,
                predictions_state
            )
        }

        return metrics

    def save(self, directory):
        os.makedirs(directory, exist_ok=True)

        self.classifier.model.save(directory)

        with open(f"{directory}/parameters.json", "w") as f:
            json.dump({
                "loc": self.classifier.loc.tolist(),
                "scale": self.classifier.scale.tolist(),
                "day_threshold": self.classifier.day_threshold,
                "night_threshold": self.classifier.night_threshold,
                "parameters": [
                    self.transformer.parameters[i].tolist()
                    for i in range(len(self.transformer.parameters))
                ]
            }, f)

    def load(self, directory):
        self.classifier = Classifier()
        self.classifier.model = tf.keras.models.load_model(directory)

        with open(f"{directory}/parameters.json", "r") as f:
            parameters = json.load(f)

        self.classifier.loc = np.array(parameters["loc"])
        self.classifier.scale = np.array(parameters["scale"])

        self.classifier.day_threshold = float(
            parameters.get("day_threshold", 0.5)
        )

        self.classifier.night_threshold = float(
            parameters.get("night_threshold", 0.5)
        )

        self.transformer = Transformer()
        self.transformer.parameters = (
            np.array(parameters["parameters"][0], np.int32),
            np.array(parameters["parameters"][1], np.int32),
            np.array(parameters["parameters"][2], np.float32)
        )


# ============================================================
# DETERMINISM
# ============================================================

def set_global_determinism(seed):
    os.environ["PYTHONHASHSEED"] = str(seed)

    random.seed(seed)
    tf.random.set_seed(seed)
    np.random.seed(seed)

    os.environ["TF_DETERMINISTIC_OPS"] = "1"
    os.environ["TF_CUDNN_DETERMINISTIC"] = "1"

    tf.config.threading.set_inter_op_parallelism_threads(1)
    tf.config.threading.set_intra_op_parallelism_threads(1)