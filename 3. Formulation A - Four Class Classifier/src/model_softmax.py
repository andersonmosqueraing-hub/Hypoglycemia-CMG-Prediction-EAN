import os
import logging
import random
import json
import itertools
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
# TARGET HELPERS: 4-STATE (SOFTMAX)
# ============================================================
#
# The input sequences are UNCHANGED. They still carry day/night event
# flags. What changes is that those two flags are collapsed into a single
# mutually-exclusive state label BEFORE training, and the network models
# that label directly with a softmax over 4 units.
#
#     state = day + 2 * night
#
#         0 = no event       [0, 0]
#         1 = day only       [1, 0]
#         2 = night only     [0, 1]
#         3 = day and night  [1, 1]
#
# Mathematically this replaces two independent Bernoulli marginals
#
#     P(day | x)   = sigmoid(w_d . x)
#     P(night | x) = sigmoid(w_n . x)
#
# with one categorical distribution
#
#     P(state = k | x) = exp(w_k . x) / sum_j exp(w_j . x)
#
# The normalising denominator couples the four outcomes: raising one
# lowers the others, and every class -- including the rare "night only"
# -- gets its own parameter vector and its own gradient signal. The
# conditional-independence assumption implicit in thresholding two
# marginals is gone.


def get_multilabel_targets_from_sequences(sequences):
    """
    Returns a 2-column multi-label target matrix:

        column 0 = day_event
        column 1 = night_event

    Retained because the sequence format is unchanged and because the
    day/night marginals are still useful for reporting.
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

        0 = no event       [0, 0]
        1 = day only       [1, 0]
        2 = night only     [0, 1]
        3 = day and night  [1, 1]
    """

    y_multi = np.asarray(y_multi).astype(int)

    day = y_multi[:, 0]
    night = y_multi[:, 1]

    return (day + 2 * night).astype(int)


def state_to_multilabel(state):
    """
    Inverse of multilabel_to_state. Recovers the 2-column day/night form
    from an integer state vector, so downstream code and result frames
    that still expect day/night columns keep working.
    """

    state = np.asarray(state).astype(int)

    day = (state & 1).astype(int)
    night = ((state >> 1) & 1).astype(int)

    return np.column_stack([day, night])


def get_state_targets_from_sequences(sequences):
    """
    Integer state targets in {0, 1, 2, 3} -- the training target for the
    softmax model. Integers rather than one-hot, so the loss is
    SparseCategoricalCrossentropy.
    """

    return multilabel_to_state(
        get_multilabel_targets_from_sequences(sequences)
    ).astype(np.int32)


def marginals_from_state_proba(probabilities):
    """
    Recovers day/night marginal probabilities from the 4-state posterior:

        P(day)   = P(state 1) + P(state 3)
        P(night) = P(state 2) + P(state 3)

    Reported as SECONDARY quantities only. They exist so results remain
    comparable with the earlier two-head experiments; the model-level
    multiclass AUC is the primary discrimination metric now.
    """

    probabilities = np.asarray(probabilities, dtype=float)

    p_day = probabilities[:, 1] + probabilities[:, 3]
    p_night = probabilities[:, 2] + probabilities[:, 3]

    return p_day, p_night


# ============================================================
# COST-SENSITIVE DECISIONS (ELKAN)
# ============================================================
#
# Elkan, "The Foundations of Cost-Sensitive Learning" (IJCAI'01).
#
# Eq. (2) -- the familiar p* = c_FP / (c_FP + c_FN) -- is the TWO-CLASS
# special case. It does not apply here, because there is no longer a
# binary decision to threshold: there are four mutually exclusive
# actions. The governing result is Eq. (1), the general Bayes decision
# rule, of which Eq. (2) is the two-class solution:
#
#     predict  argmin_i  sum_j  P(j | x) C(i, j)
#
# where C(i, j) is the cost of predicting state i when the truth is
# state j. This is exactly what the softmax output makes available:
# a full posterior over all four states, rather than two marginals whose
# joint had to be assumed.
#
# Setting C to 0 on the diagonal and 1 everywhere else recovers argmax.


STATE_NAMES = ["no_event", "day_only", "night_only", "day_and_night"]


def elkan_binary_threshold(c_fp, c_fn, c_tn=0.0, c_tp=0.0):
    """
    Elkan Eq. (2), the two-class threshold. Retained for reference and
    for reporting the implied cost ratio of any legacy threshold; it is
    NOT used by the softmax decision rule.

        p* = (c_fp - c_tn) / (c_fp - c_tn + c_fn - c_tp)
    """

    if not c_fp > c_tn:
        raise ValueError("reasonableness violated: c_fp must exceed c_tn")

    if not c_fn > c_tp:
        raise ValueError("reasonableness violated: c_fn must exceed c_tp")

    return (c_fp - c_tn) / ((c_fp - c_tn) + (c_fn - c_tp))


def build_cost_matrix(
    miss_day=1.0,
    miss_night=1.0,
    false_day=1.0,
    false_night=1.0,
    both_missed_extra=0.0
):
    """
    Builds C[predicted_state, true_state] from five interpretable costs
    instead of twelve hand-written cells, which is where incoherent
    matrices come from.

        miss_day          cost of failing to flag a real day event
        miss_night        cost of failing to flag a real night event
        false_day         cost of a spurious day alarm
        false_night       cost of a spurious night alarm
        both_missed_extra EXTRA penalty when a day+night week is called
                          "no event" -- the term that makes the matrix
                          non-additive. With it at 0 the matrix
                          decomposes and two independent thresholds
                          would have been optimal; above 0 the joint
                          posterior is genuinely required.

    The diagonal is 0 by construction: a correct call costs nothing.
    """

    C = np.zeros((4, 4), dtype=float)

    for i in range(4):
        day_i, night_i = i & 1, (i >> 1) & 1

        for j in range(4):
            day_j, night_j = j & 1, (j >> 1) & 1

            cost = 0.0

            if day_i == 0 and day_j == 1:
                cost += miss_day
            elif day_i == 1 and day_j == 0:
                cost += false_day

            if night_i == 0 and night_j == 1:
                cost += miss_night
            elif night_i == 1 and night_j == 0:
                cost += false_night

            if i == 0 and j == 3:
                cost += both_missed_extra

            C[i, j] = cost

    return C


def bayes_decision(probabilities, cost_matrix):
    """
    Elkan Eq. (1). probabilities is (n, 4); cost_matrix is C[pred, true].
    Returns the cost-minimising state for each row.
    """

    probabilities = np.asarray(probabilities, dtype=float)

    if cost_matrix is None:
        return np.argmax(probabilities, axis=1).astype(int)

    cost_matrix = np.asarray(cost_matrix, dtype=float)

    expected_cost = probabilities @ cost_matrix.T

    return np.argmin(expected_cost, axis=1).astype(int)


def expected_cost(probabilities, cost_matrix, decisions):
    """Mean expected cost of a decision vector under the posterior."""

    probabilities = np.asarray(probabilities, dtype=float)
    cost_matrix = np.asarray(cost_matrix, dtype=float)

    per_row = (probabilities @ cost_matrix.T)[
        np.arange(len(probabilities)), decisions
    ]

    return float(np.mean(per_row))


def search_cost_matrix(
    probabilities,
    state_true,
    miss_day_grid=(1, 2, 3, 5, 8),
    miss_night_grid=(1, 2, 3, 5, 8, 12),
    false_day_grid=(1,),
    false_night_grid=(1,),
    both_missed_extra_grid=(0, 2, 5),
    objective="mcc",
    min_recall_weight=0.0
):
    """
    The softmax analogue of the two-threshold grid search.

    There are no thresholds left to tune, so the free parameters are the
    entries of the cost matrix. This searches the five interpretable
    costs above and returns the matrix whose Bayes decisions score best.

    objective:
        "mcc"    maximise multiclass MCC (Gorodkin R_K)
        "blend"  maximise mcc + min_recall_weight * worst-class recall,
                 which is what protects the rare "night only" state --
                 aggregate MCC alone will trade it away

    RUN THIS ON TRAINING (or out-of-fold) DATA ONLY. A cost matrix
    selected on the evaluation partition is not a validated decision
    rule.
    """

    probabilities = np.asarray(probabilities, dtype=float)
    state_true = np.asarray(state_true, dtype=int)

    best = None

    for md, mn, fd, fn, extra in itertools.product(
        miss_day_grid,
        miss_night_grid,
        false_day_grid,
        false_night_grid,
        both_missed_extra_grid
    ):
        C = build_cost_matrix(
            miss_day=md,
            miss_night=mn,
            false_day=fd,
            false_night=fn,
            both_missed_extra=extra
        )

        decisions = bayes_decision(probabilities, C)

        mcc = matthews_corrcoef(state_true, decisions)

        recalls = recall_score(
            state_true,
            decisions,
            average=None,
            labels=[0, 1, 2, 3],
            zero_division=0
        )

        if objective == "mcc":
            score = mcc
        elif objective == "blend":
            score = mcc + min_recall_weight * float(np.min(recalls))
        else:
            raise ValueError("objective must be 'mcc' or 'blend'")

        candidate = {
            "score": float(score),
            "mcc": float(mcc),
            "min_recall": float(np.min(recalls)),
            "recalls": recalls,
            "cost_matrix": C,
            "costs": {
                "miss_day": md,
                "miss_night": mn,
                "false_day": fd,
                "false_night": fn,
                "both_missed_extra": extra
            }
        }

        if best is None or candidate["score"] > best["score"]:
            best = candidate

    return best


# ============================================================
# TRANSFORMER: MiniRocket inside the model
# ============================================================

class Transformer:
    """
    Fit MiniRocket on training sequences only.
    Transform train/test sequences using the fitted MiniRocket parameters.

    UNCHANGED from the two-head version -- the input pipeline is identical.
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
# EARLY STOPPING: model-level multiclass macro AUC
# ============================================================

class MulticlassMacroAUCEarlyStopping(tf.keras.callbacks.Callback):
    """
    Early stopping on the MODEL-LEVEL multiclass macro AUC (one-vs-rest
    over the four states), replacing the per-head macro AUC used by the
    two-sigmoid version.

    roc_auc_score with multi_class="ovr" needs every class present in the
    validation split; the internal split is stratified on state, so this
    holds unless a class is vanishingly rare, and falls back to 0.5 if not.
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
                multi_class="ovr",
                average="macro",
                labels=[0, 1, 2, 3]
            )
        except ValueError:
            current_macro_auc = 0.5

        logs["val_multiclass_macro_auc"] = current_macro_auc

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
                    f"Val multiclass macro AUC stalled for "
                    f"{self.patience} epochs."
                )

                print(
                    f">>> Restoring best weights with peak val "
                    f"multiclass macro AUC: {self.best_auc:.4f}"
                )

                if self.best_weights is not None:
                    self.model.set_weights(self.best_weights)


# ============================================================
# CLASSIFIER: softmax over 4 states
# ============================================================

class Classifier:
    """
    Single dense layer, 4 units, softmax activation, sparse categorical
    cross-entropy. Decisions are made by the Elkan Bayes rule over the
    posterior, using self.cost_matrix (None => argmax).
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
        cost_matrix=None
    ):
        self.cost_matrix = (
            None if cost_matrix is None
            else np.asarray(cost_matrix, dtype=float)
        )

        # targets arrive as integer states in {0, 1, 2, 3}
        targets = np.asarray(targets).astype(np.int32)

        # ============================================================
        # 1. Stratified internal validation split (on state directly)
        # ============================================================

        sss = StratifiedShuffleSplit(
            n_splits=1,
            test_size=0.2,
            random_state=seed
        )

        inner_train_idx, inner_val_idx = next(
            sss.split(features, targets)
        )

        X_train_raw = features[inner_train_idx]
        X_val_raw = features[inner_val_idx]

        y_train = targets[inner_train_idx]
        y_val = targets[inner_val_idx]

        # ============================================================
        # 2. Scale using internal training only
        # ============================================================

        loc = np.mean(X_train_raw, axis=0)
        scale = np.std(X_train_raw, axis=0, ddof=1)
        scale = np.where(scale == 0, 1.0, scale)

        X_train = (X_train_raw - loc) / scale
        X_val = (X_val_raw - loc) / scale

        # ============================================================
        # 3. No oversampling, no class weights -- imbalance is handled
        #    at the decision stage by the cost matrix, not in training.
        # ============================================================

        set_global_determinism(seed)

        model = tf.keras.models.Sequential([
            tf.keras.layers.Dense(
                units=4,
                kernel_regularizer=tf.keras.regularizers.L1L2(
                    l1=l1_penalty,
                    l2=l2_penalty
                ),
                activation="softmax"
            )
        ])

        model.compile(
            optimizer=tf.keras.optimizers.Adam(
                learning_rate=learning_rate
            ),
            loss=tf.keras.losses.SparseCategoricalCrossentropy(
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

        auc_early_stopping = MulticlassMacroAUCEarlyStopping(
            validation_data=(X_val, y_val),
            patience=25,
            start_from_epoch=50
        )

        loss_early_stopping = tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=25,
            restore_best_weights=False,
            start_from_epoch=50,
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
        # 4. Save objects
        # ============================================================

        self.history = history
        self.model = model
        self.loc = loc
        self.scale = scale

        self.inner_train_state_distribution = np.bincount(
            y_train,
            minlength=4
        )

        self.inner_val_state_distribution = np.bincount(
            y_val,
            minlength=4
        )

    def predict(self, features):
        features = (features - self.loc) / self.scale

        probabilities = self.model.predict(
            features,
            verbose=0
        )

        predictions_state = bayes_decision(
            probabilities,
            getattr(self, "cost_matrix", None)
        )

        predictions_multilabel = state_to_multilabel(
            predictions_state
        )

        return predictions_multilabel, probabilities, predictions_state


# ============================================================
# MODEL: MiniRocket + softmax 4-state classifier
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
        cost_matrix=None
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

        targets = get_state_targets_from_sequences(
            sequences
        )

        # ============================================================
        # 2. Fit softmax classifier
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
            cost_matrix=cost_matrix
        )

        self.transformer = transformer
        self.classifier = classifier

    def fit_cost_matrix(self, sequences, **search_kwargs):
        """
        Selects the cost matrix on the TRAINING sequences and installs it.

        Call this after fit(), passing the SAME sequences used for
        training (or an out-of-fold set). Never pass the test partition
        or an external cohort: the cost matrix is a fitted decision
        parameter, and choosing it on the evaluation data reproduces the
        selection bias that invalidated the earlier threshold searches.
        """

        features = self.transformer.transform(sequences=sequences)

        _, probabilities, _ = self.classifier.predict(features)

        state_true = get_state_targets_from_sequences(sequences)

        best = search_cost_matrix(
            probabilities,
            state_true,
            **search_kwargs
        )

        self.classifier.cost_matrix = best["cost_matrix"]

        return best

    def predict(self, sequences):
        features = self.transformer.transform(
            sequences=sequences
        )

        predictions_multilabel, probabilities, predictions_state = \
            self.classifier.predict(features)

        true_multilabel = get_multilabel_targets_from_sequences(
            sequences
        ).astype(int)

        true_state = multilabel_to_state(
            true_multilabel
        )

        p_day, p_night = marginals_from_state_proba(probabilities)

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

            "prob_no_event": probabilities[:, 0],
            "prob_day_only": probabilities[:, 1],
            "prob_night_only": probabilities[:, 2],
            "prob_day_and_night": probabilities[:, 3],

            # derived marginals, kept for continuity with earlier runs
            "prob_day_event": p_day,
            "prob_night_event": p_night
        })

        return results

    def predict_proba(self, sequences):
        features = self.transformer.transform(
            sequences=sequences
        )

        predictions_multilabel, probabilities, predictions_state = \
            self.classifier.predict(features)

        return predictions_multilabel, probabilities, predictions_state

    def evaluate(self, sequences):
        true_multilabel = get_multilabel_targets_from_sequences(
            sequences
        ).astype(int)

        true_state = multilabel_to_state(
            true_multilabel
        )

        predictions_multilabel, probabilities, predictions_state = \
            self.predict_proba(sequences)

        # ============================================================
        # PRIMARY: model-level multiclass discrimination
        # ============================================================

        try:
            multiclass_macro_auc = roc_auc_score(
                true_state,
                probabilities,
                multi_class="ovr",
                average="macro",
                labels=[0, 1, 2, 3]
            )
        except ValueError:
            multiclass_macro_auc = np.nan

        try:
            multiclass_weighted_auc = roc_auc_score(
                true_state,
                probabilities,
                multi_class="ovr",
                average="weighted",
                labels=[0, 1, 2, 3]
            )
        except ValueError:
            multiclass_weighted_auc = np.nan

        # per-state one-vs-rest AUC, so a weak state is visible
        per_state_auc = {}

        for k, name in enumerate(STATE_NAMES):
            binary_true = (true_state == k).astype(int)

            try:
                per_state_auc[f"auc_{name}"] = roc_auc_score(
                    binary_true,
                    probabilities[:, k]
                )
            except ValueError:
                per_state_auc[f"auc_{name}"] = np.nan

        # ============================================================
        # SECONDARY: derived day/night marginals, for comparability
        # with the two-head experiments only
        # ============================================================

        p_day, p_night = marginals_from_state_proba(probabilities)

        day_true = true_multilabel[:, 0]
        night_true = true_multilabel[:, 1]

        day_pred = predictions_multilabel[:, 0]
        night_pred = predictions_multilabel[:, 1]

        try:
            derived_day_auc = roc_auc_score(day_true, p_day)
        except ValueError:
            derived_day_auc = np.nan

        try:
            derived_night_auc = roc_auc_score(night_true, p_night)
        except ValueError:
            derived_night_auc = np.nan

        # ============================================================
        # 4-state confusion metrics
        # ============================================================

        state_f1_per_class = f1_score(
            true_state,
            predictions_state,
            average=None,
            labels=[0, 1, 2, 3],
            zero_division=0
        )

        state_recall_per_class = recall_score(
            true_state,
            predictions_state,
            average=None,
            labels=[0, 1, 2, 3],
            zero_division=0
        )

        metrics = {
            "multiclass_macro_auc": multiclass_macro_auc,
            "multiclass_weighted_auc": multiclass_weighted_auc,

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
                labels=[0, 1, 2, 3],
                zero_division=0
            ),
            "state_mcc": matthews_corrcoef(
                true_state,
                predictions_state
            ),
            "state_min_recall": float(np.min(state_recall_per_class)),

            "derived_day_auc": derived_day_auc,
            "derived_night_auc": derived_night_auc,

            "day_f1": f1_score(day_true, day_pred, zero_division=0),
            "night_f1": f1_score(night_true, night_pred, zero_division=0),
            "day_precision": precision_score(
                day_true, day_pred, zero_division=0
            ),
            "night_precision": precision_score(
                night_true, night_pred, zero_division=0
            ),
            "day_recall": recall_score(
                day_true, day_pred, zero_division=0
            ),
            "night_recall": recall_score(
                night_true, night_pred, zero_division=0
            )
        }

        metrics.update(per_state_auc)

        for k, name in enumerate(STATE_NAMES):
            metrics[f"f1_{name}"] = float(state_f1_per_class[k])

        for k, name in enumerate(STATE_NAMES):
            metrics[f"recall_{name}"] = float(state_recall_per_class[k])

        return metrics

    def confusion(self, sequences):
        """4x4 confusion matrix as a labelled DataFrame (rows true)."""

        true_state = get_state_targets_from_sequences(sequences)

        _, _, predictions_state = self.predict_proba(sequences)

        cm = np.zeros((4, 4), dtype=int)
        np.add.at(cm, (true_state, predictions_state), 1)

        return pd.DataFrame(
            cm,
            index=pd.Index(STATE_NAMES, name="true"),
            columns=pd.Index(STATE_NAMES, name="predicted")
        )

    def save(self, directory):
        os.makedirs(directory, exist_ok=True)

        self.classifier.model.save(directory)

        cost_matrix = getattr(self.classifier, "cost_matrix", None)

        with open(f"{directory}/parameters.json", "w") as f:
            json.dump({
                "loc": self.classifier.loc.tolist(),
                "scale": self.classifier.scale.tolist(),
                "cost_matrix": (
                    None if cost_matrix is None
                    else np.asarray(cost_matrix).tolist()
                ),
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

        cost_matrix = parameters.get("cost_matrix", None)

        self.classifier.cost_matrix = (
            None if cost_matrix is None
            else np.array(cost_matrix, dtype=float)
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