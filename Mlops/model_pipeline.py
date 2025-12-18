import os
import joblib
import numpy as np
import pandas as pd
import mlflow
import mlflow.sklearn

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import (
    RobustScaler,
    FunctionTransformer,
)
from sklearn.compose import ColumnTransformer
from sklearn.svm import LinearSVC
from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
)


ARTIFACT_DIR = "artifacts"
SPLITS_PATH = os.path.join(ARTIFACT_DIR, "splits.joblib")
Y_TRAIN_PATH = os.path.join(ARTIFACT_DIR, "y_train.joblib")
Y_TEST_PATH = os.path.join(ARTIFACT_DIR, "y_test.joblib")


# =========================
# Préprocessing
# =========================

def drop_highly_correlated_features(num_df, threshold=0.92):
    """
    Drops features that are highly correlated with others
    using upper-triangle correlation filtering.
    """
    corr_matrix = num_df.corr().abs()
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    tri_df = corr_matrix.mask(mask)

    to_drop = [col for col in tri_df.columns if any(tri_df[col] > threshold)]
    reduced_df = num_df.drop(columns=to_drop)

    return reduced_df, to_drop


def compute_skewness_groups(df, very_high_thr=2.0, high_thr=1.0):
    """
    Computes skewness per feature and groups them into
    very high, strong, and mild skewness categories.
    """
    skew_series = df.skew().sort_values(ascending=False)

    skew_df = (
        skew_series
        .to_frame(name="skewness")
        .reset_index()
        .rename(columns={"index": "feature"})
    )

    very_high = skew_df.loc[
        skew_df["skewness"].abs() > very_high_thr, "feature"
    ].tolist()

    strong = skew_df.loc[
        (skew_df["skewness"].abs() > high_thr)
        & (skew_df["skewness"].abs() <= very_high_thr),
        "feature",
    ].tolist()

    mild = skew_df.loc[
        skew_df["skewness"].abs() <= high_thr, "feature"
    ].tolist()

    groups = {
        "very_high": very_high,
        "strong": strong,
        "mild": mild,
    }

    return skew_df, groups


def build_log1p_preprocessor(skewness_groups):
    """
    Builds a ColumnTransformer that applies log1p
    to very high + strong skewed features.
    """
    log1p_features = (
        skewness_groups["very_high"] + skewness_groups["strong"]
    )

    log1p_transformer = FunctionTransformer(
        np.log1p, validate=False
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("log1p", log1p_transformer, log1p_features)
        ],
        remainder="passthrough",
    )

    return preprocessor, log1p_features


def make_scaled_df(X, scaler):
    """
    Fits the scaler on X and returns a scaled DataFrame
    with preserved index and columns.
    """
    X_scaled = scaler.fit_transform(X)
    return pd.DataFrame(
        X_scaled,
        index=X.index,
        columns=X.columns,
    )


def build_feature_sets_for_models(X_prepared, models=("xgb", "svm")):
    """
    Builds only the required feature sets based on selected models.
    """
    X_sets = {}

    if "xgb" in models:
        X_sets["raw"] = X_prepared.copy()

    if "svm" in models:
        X_sets["robust"] = make_scaled_df(X_prepared, RobustScaler())

    return X_sets


def create_binary_target(df, target_col="diagnosis"):
    """
    Creates binary target: 1 = Malignant, 0 = Benign.
    """
    return df[target_col].map({"M": 1, "B": 0})


def train_test_split_with_indices(
    X_base,
    y,
    test_size=0.3,
    random_state=42,
):
    """
    Performs stratified train-test split and
    returns train/test indices.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X_base,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )

    return (
        X_train.index,
        X_test.index,
        y_train,
        y_test,
    )


def build_train_test_sets(X_sets, train_idx, test_idx):
    """
    Builds train/test splits for all feature sets.
    """
    splits = {}

    for key, X in X_sets.items():
        splits[key] = {
            "X_train": X.loc[train_idx],
            "X_test": X.loc[test_idx],
        }

    return splits


def prepare_data(
    csv_path,
    models=("xgb", "svm"),
    corr_threshold=0.92,
    save=True,
):
    PREPROCESSOR_PATH = os.path.join(ARTIFACT_DIR, "preprocessor.joblib")
    FEATURES_PATH = os.path.join(ARTIFACT_DIR, "features.joblib")

    df = pd.read_csv(csv_path)

    # 🔴 DROP USELESS COLUMN FIRST
    if "Unnamed: 32" in df.columns:
        df = df.drop(columns=["Unnamed: 32"])

    # ⚠ ici id est encore gardé ; à retirer plus tard si besoin
    num_df = df.drop(columns=["diagnosis"])
    y = create_binary_target(df)

    num_df, _ = drop_highly_correlated_features(
        num_df, threshold=corr_threshold
    )
    _, skew_groups = compute_skewness_groups(num_df)
    preprocessor, _ = build_log1p_preprocessor(skew_groups)

    X_prepared = pd.DataFrame(
        preprocessor.fit_transform(num_df),
        index=num_df.index,
        columns=num_df.columns,
    )

    X_sets = build_feature_sets_for_models(X_prepared, models=models)

    train_idx, test_idx, y_train, y_test = train_test_split_with_indices(
        num_df, y
    )
    splits = build_train_test_sets(X_sets, train_idx, test_idx)

    if save:
        os.makedirs(ARTIFACT_DIR, exist_ok=True)
        joblib.dump(splits, SPLITS_PATH)
        joblib.dump(y_train, Y_TRAIN_PATH)
        joblib.dump(y_test, Y_TEST_PATH)
        joblib.dump(preprocessor, PREPROCESSOR_PATH)
        joblib.dump(list(num_df.columns), FEATURES_PATH)

    return splits, y_train, y_test


def load_prepared_data(csv_path=None):
    """
    Loads prepared data if available, otherwise prepares it.
    """
    if (
        os.path.exists(SPLITS_PATH)
        and os.path.exists(Y_TRAIN_PATH)
        and os.path.exists(Y_TEST_PATH)
    ):
        splits = joblib.load(SPLITS_PATH)
        y_train = joblib.load(Y_TRAIN_PATH)
        y_test = joblib.load(Y_TEST_PATH)
    else:
        if csv_path is None:
            raise ValueError("CSV path required to prepare data.")
        splits, y_train, y_test = prepare_data(csv_path)

    return splits, y_train, y_test


# =========================
# Modeling
# =========================

def save_model(model, filepath):
    os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)
    joblib.dump(model, filepath)


def train_linear_svm(
    X_train,
    y_train,
    C=0.1,
    class_weight={0: 1, 1: 3},
    max_iter=5000,
):
    """
    Trains the final cost-sensitive Linear SVM
    with frozen, validated hyperparameters.
    """
    model = LinearSVC(
        loss="squared_hinge",
        dual="auto",
        C=C,
        class_weight=class_weight,
        max_iter=max_iter,
    )

    model.fit(X_train, y_train)
    return model


def train_xgboost(
    X_train,
    y_train,
    colsample_bytree=0.8001125833417065,
    gamma=0.21430022688291117,
    learning_rate=0.13366880986028204,
    max_depth=6,
    min_child_weight=2,
    n_estimators=643,
    reg_alpha=0.41622132040021087,
    reg_lambda=1.0308477766956905,
    subsample=0.7545474901621302,
    random_state=42,
):
    """
    Trains the final XGBoost classifier with frozen, validated hyperparameters.
    """
    model = XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        use_label_encoder=False,
        colsample_bytree=colsample_bytree,
        gamma=gamma,
        learning_rate=learning_rate,
        max_depth=max_depth,
        min_child_weight=min_child_weight,
        n_estimators=n_estimators,
        reg_alpha=reg_alpha,
        reg_lambda=reg_lambda,
        subsample=subsample,
        random_state=random_state,
        n_jobs=-1,
    )

    model.fit(X_train, y_train)
    return model


def train(csv_path="data.csv"):
    """
    Entraîne les modèles SVM + XGBoost et loggue dans MLflow.
    """
    # Config MLflow (ajoute set_tracking_uri si tu utilises un serveur externe)
    mlflow.set_experiment("breast_cancer_experiment")

    splits, y_train, y_test = load_prepared_data(csv_path)
    X_train_svm = splits["robust"]["X_train"]
    X_train_xgb = splits["raw"]["X_train"]
    X_test_svm = splits["robust"]["X_test"]
    X_test_xgb = splits["raw"]["X_test"]

    # Autolog pour scikit-learn + XGBoost
    mlflow.sklearn.autolog(log_models=False)

    with mlflow.start_run(run_name="svm_xgb_final_models"):
        # ---------- SVM ----------
        svm_model = train_linear_svm(X_train_svm, y_train)
        save_model(svm_model, "linear_svm.joblib")

        svm_scores = svm_model.decision_function(X_test_svm)
        svm_results, _ = evaluate_with_threshold(
            y_true=y_test,
            scores=svm_scores,
            threshold=-0.03999239858199275,
            auc_ok=False,
        )

        # log params & metrics SVM
        mlflow.log_param("svm_C", 0.1)
        mlflow.log_param("svm_class_weight", {0: 1, 1: 3})
        for k, v in svm_results.items():
            if v is not None:
                mlflow.log_metric(f"svm_{k}", float(v))

        mlflow.sklearn.log_model(
            svm_model,
            name="linear_svm",        # <- nom simple, sans slash
        )

        # ---------- XGBoost ----------
        xgb_model = train_xgboost(X_train_xgb, y_train)
        save_model(xgb_model, "xgboost.joblib")

        xgb_probs = xgb_model.predict_proba(X_test_xgb)[:, 1]
        xgb_results, _ = evaluate_with_threshold(
            y_true=y_test,
            scores=xgb_probs,
            threshold=0.05,
            auc_ok=True,
        )

        for k, v in xgb_results.items():
            if v is not None:
                mlflow.log_metric(f"xgb_{k}", float(v))

        mlflow.sklearn.log_model(
            xgb_model,
            name="xgboost",           # <- idem ici
        )




# =========================
# Évaluation
# =========================

def evaluate_with_threshold(
    y_true,
    scores,
    threshold,
    auc_ok=True,
):
    """
    Evaluates predictions given raw scores and a fixed threshold.
    """
    y_pred = (scores >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    results = {
        "accuracy": accuracy_score(y_true, y_pred),
        "sensitivity": recall_score(y_true, y_pred, pos_label=1),
        "specificity": recall_score(y_true, y_pred, pos_label=0),
        "f1_malignant": f1_score(y_true, y_pred, pos_label=1),
        "false_negatives": fn,
    }

    if auc_ok:
        results["roc_auc"] = roc_auc_score(y_true, scores)
    else:
        results["roc_auc"] = None

    return results, cm


def evaluate_linear_svm(
    model_path,
    X_test,
    y_test,
    threshold=-0.03999239858199275,
):
    """
    Evaluates a trained Linear SVM on the test set
    using a frozen decision threshold.
    """
    model = joblib.load(model_path)
    scores = model.decision_function(X_test)

    results, cm = evaluate_with_threshold(
        y_true=y_test,
        scores=scores,
        threshold=threshold,
        auc_ok=False,  # Linear SVM has no probability ROC
    )

    results["model"] = "Linear SVM"
    results["threshold"] = threshold

    return results, cm


def evaluate_xgboost(
    model_path,
    X_test,
    y_test,
    threshold=0.05,
):
    """
    Evaluates a trained XGBoost model on the test set
    using a frozen probability threshold.
    """
    model = joblib.load(model_path)
    probs = model.predict_proba(X_test)[:, 1]

    results, cm = evaluate_with_threshold(
        y_true=y_test,
        scores=probs,
        threshold=threshold,
        auc_ok=True,
    )

    results["model"] = "XGBoost"
    results["threshold"] = threshold

    return results, cm


def display_metrics(results_list):
    df = pd.DataFrame(results_list)

    # Order columns explicitly
    df = df[
        [
            "model",
            "accuracy",
            "sensitivity",
            "specificity",
            "f1_malignant",
            "false_negatives",
            "roc_auc",
            "threshold",
        ]
    ]

    # Round for readability
    df = df.round(
        {
            "accuracy": 3,
            "sensitivity": 3,
            "specificity": 3,
            "f1_malignant": 3,
            "roc_auc": 3,
            "threshold": 4,
        }
    )

    print("\n📊 Evaluation Summary")
    print(df.to_string(index=False))


def evaluate():
    splits, _, y_test = load_prepared_data()

    svm_results, _ = evaluate_linear_svm(
        "linear_svm.joblib",
        splits["robust"]["X_test"],
        y_test,
    )

    xgb_results, _ = evaluate_xgboost(
        "xgboost.joblib",
        splits["raw"]["X_test"],
        y_test,
    )

    return svm_results, xgb_results

