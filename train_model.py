import json
import warnings
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import OneHotEncoder, label_binarize
from xgboost import XGBClassifier
warnings.filterwarnings("ignore", category=UserWarning)
ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "diabetic_data.csv"
MODEL_PATH = ROOT / "backend" / "models" / "model_bundle.joblib"
OUTPUT_DIR = ROOT / "outputs"
TARGET_MAP = {"NO": 0, ">30": 1, "<30": 2}
CLASS_NAMES = {0: "No Readmission", 1: "Late Readmission (>30 days)", 2: "Early Readmission (<30 days)"}
AGE_MAP = {
    "[0-10)": 5, "[10-20)": 15, "[20-30)": 25,
    "[30-40)": 35, "[40-50)": 45, "[50-60)": 55,
    "[60-70)": 65, "[70-80)": 75, "[80-90)": 85,
    "[90-100)": 95
}
AGE_GROUPS = ["Under 40", "40-59", "60+"]
def diagnosis_category(value):
    """Map ICD-9 diagnosis codes to broad, transparent clinical categories."""
    if pd.isna(value) or str(value).strip() in {"", "?", "Unknown", "nan"}:
        return "Unknown"
    code = str(value).strip()
    if code.endswith(".0"):
        code = code[:-2]
    if code.startswith("V"):
        return "Supplementary factors / health services (V codes)"
    if code.startswith("E"):
        return "External causes (E codes)"
    try:
        number = int(float(code))
    except (ValueError, TypeError):
        return "Other / unclassified"
    if 1 <= number <= 139:
        return "Infectious and parasitic diseases"
    if 140 <= number <= 239:
        return "Neoplasms"
    if 240 <= number <= 279:
        return "Endocrine, nutritional and metabolic diseases"
    if 280 <= number <= 289:
        return "Blood and blood-forming diseases"
    if 290 <= number <= 319:
        return "Mental disorders"
    if 320 <= number <= 389:
        return "Nervous system and sense-organ diseases"
    if 390 <= number <= 459:
        return "Circulatory system diseases"
    if 460 <= number <= 519:
        return "Respiratory system diseases"
    if 520 <= number <= 579:
        return "Digestive system diseases"
    if 580 <= number <= 629:
        return "Genitourinary system diseases"
    if 630 <= number <= 679:
        return "Pregnancy, childbirth and puerperium"
    if 680 <= number <= 709:
        return "Skin and subcutaneous tissue diseases"
    if 710 <= number <= 739:
        return "Musculoskeletal and connective tissue diseases"
    if 740 <= number <= 759:
        return "Congenital anomalies"
    if 760 <= number <= 779:
        return "Perinatal conditions"
    if 780 <= number <= 799:
        return "Symptoms, signs and ill-defined conditions"
    if 800 <= number <= 999:
        return "Injury and poisoning"
    return "Other / unclassified"
def make_features(frame):
    """Create model inputs; IDs and target are excluded from predictors."""
    X = frame.drop(
        columns=["encounter_id", "patient_nbr", "weight", "payer_code", "readmitted"],
        errors="ignore"
    ).copy()
    X = X.replace("?", np.nan)
    X["age"] = X["age"].map(AGE_MAP)
    for col in X.columns:
        if X[col].dtype == "object":
            X[col] = X[col].fillna("Unknown").astype(str)
        else:
            X[col] = pd.to_numeric(X[col], errors="coerce")
    return X
def age_group_from_age(age_value):
    try:
        age = float(age_value)
    except (TypeError, ValueError):
        return "Unknown"
    if age < 40:
        return "Under 40"
    if age < 60:
        return "40-59"
    return "60+"
def safe_auc(y_true, probabilities, labels):
    try:
        y_bin = label_binarize(y_true, classes=labels)
        if y_bin.shape[1] != probabilities.shape[1]:
            return np.nan
        return float(roc_auc_score(y_bin, probabilities, average="macro", multi_class="ovr"))
    except (ValueError, TypeError):
        return np.nan
def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}\nPlace diabetic_data.csv inside the project's data folder."
        )
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA_PATH)
    required = {"readmitted", "patient_nbr", "age"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
    print("Dataset loaded:", df.shape)
    df = df[df["readmitted"].isin(TARGET_MAP)].copy()
    y = df["readmitted"].map(TARGET_MAP).astype(int)
    groups = df["patient_nbr"]
    # NOVELTY 1: Patient-level separation. StratifiedGroupKFold ensures no
    # patient_nbr occurs in both training and test partitions.
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    train_idx, test_idx = next(splitter.split(df, y, groups))
    train_df, test_df = df.iloc[train_idx].copy(), df.iloc[test_idx].copy()
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    overlap = set(train_df["patient_nbr"]).intersection(set(test_df["patient_nbr"]))
    if overlap:
        raise RuntimeError(f"Patient leakage detected: {len(overlap)} overlapping patients.")
    X_train = make_features(train_df)
    X_test = make_features(test_df)
    feature_columns = X_train.columns.tolist()
    cat_cols = X_train.select_dtypes(include=["object", "string"]).columns.tolist()
    num_cols = [c for c in feature_columns if c not in cat_cols]
    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
            ("num", "passthrough", num_cols)
        ],
        remainder="drop"
    )
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)
    # Multiclass class weighting via sample weights (scale_pos_weight is binary-only).
    class_counts = y_train.value_counts().to_dict()
    total = len(y_train)
    class_weights = {cls: total / (len(class_counts) * count) for cls, count in class_counts.items()}
    sample_weights = y_train.map(class_weights).to_numpy()
    model = XGBClassifier(
        objective="multi:softprob",
        num_class=3,
        n_estimators=250,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        random_state=42,
        n_jobs=-1,
        eval_metric="mlogloss"
    )
    print("Training three-class XGBoost...")
    model.fit(X_train_processed, y_train, sample_weight=sample_weights)
    probabilities = model.predict_proba(X_test_processed)
    predictions = np.argmax(probabilities, axis=1)
    labels = [0, 1, 2]
    # NOVELTY 2: Age-group performance evaluation.
    age_values = test_df["age"].map(AGE_MAP)
    age_groups = age_values.map(age_group_from_age)
    age_rows = []
    for group_name in AGE_GROUPS:
        mask = (age_groups == group_name).to_numpy()
        if mask.sum() == 0:
            continue
        yt = y_test.to_numpy()[mask]
        yp = predictions[mask]
        row = {
            "age_group": group_name,
            "encounters": int(mask.sum()),
            "accuracy": float(accuracy_score(yt, yp)),
            "macro_f1": float(f1_score(yt, yp, average="macro", zero_division=0)),
            "macro_precision": float(precision_score(yt, yp, average="macro", zero_division=0)),
            "macro_recall": float(recall_score(yt, yp, average="macro", zero_division=0))
        }
        if len(np.unique(yt)) == 3:
            row["macro_roc_auc_ovr"] = safe_auc(yt, probabilities[mask], labels)
        else:
            row["macro_roc_auc_ovr"] = np.nan
        age_rows.append(row)
    pd.DataFrame(age_rows).to_csv(OUTPUT_DIR / "age_group_metrics.csv", index=False)
    # NOVELTY 3: Risk tier based on probability of ANY readmission.
    train_prob = model.predict_proba(X_train_processed)
    train_any_readmission = 1.0 - train_prob[:, 0]
    risk_thresholds = np.quantile(train_any_readmission, [1/3, 2/3]).tolist()
    any_readmission_prob = 1.0 - probabilities[:, 0]
    def risk_level(p):
        if p < risk_thresholds[0]:
            return "Low"
        if p < risk_thresholds[1]:
            return "Moderate"
        return "High"
    risk_levels = [risk_level(float(p)) for p in any_readmission_prob]
    risk_df = pd.DataFrame({
        "encounter_id": test_df["encounter_id"].values if "encounter_id" in test_df else test_df.index,
        "actual_readmitted": test_df["readmitted"].values,
        "probability_any_readmission": any_readmission_prob,
        "risk_level": risk_levels,
        "predicted_class": predictions,
        "predicted_class_name": [CLASS_NAMES[int(x)] for x in predictions]
    })
    risk_df.to_csv(OUTPUT_DIR / "risk_classification.csv", index=False)
    pd.DataFrame([{
        "low_upper_bound": risk_thresholds[0],
        "moderate_upper_bound": risk_thresholds[1],
        "method": "Training-set probability tertiles; not clinically validated"
    }]).to_csv(OUTPUT_DIR / "risk_thresholds.csv", index=False)
    # NOVELTY 4: Three-class prediction evaluation.
    report = classification_report(
        y_test, predictions, labels=labels,
        target_names=[CLASS_NAMES[i] for i in labels],
        output_dict=True, zero_division=0
    )
    pd.DataFrame(report).transpose().to_csv(OUTPUT_DIR / "three_class_classification_report.csv")
    pd.DataFrame(
        confusion_matrix(y_test, predictions, labels=labels),
        index=[f"Actual {CLASS_NAMES[i]}" for i in labels],
        columns=[f"Predicted {CLASS_NAMES[i]}" for i in labels]
    ).to_csv(OUTPUT_DIR / "confusion_matrix.csv")
    overall_metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "macro_f1": float(f1_score(y_test, predictions, average="macro", zero_division=0)),
        "macro_precision": float(precision_score(y_test, predictions, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_test, predictions, average="macro", zero_division=0)),
        "macro_roc_auc_ovr": safe_auc(y_test, probabilities, labels),
        "training_records": int(len(train_idx)),
        "testing_records": int(len(test_idx)),
        "training_patients": int(train_df["patient_nbr"].nunique()),
        "testing_patients": int(test_df["patient_nbr"].nunique()),
        "patient_overlap": int(len(overlap))
    }
    (OUTPUT_DIR / "overall_metrics.json").write_text(json.dumps(overall_metrics, indent=2))
    # NOVELTY 5: Diagnosis-based readmission analysis.
    diagnosis_rows = []
    for col in ["diag_1", "diag_2", "diag_3"]:
        if col not in df.columns:
            continue
        temp = df[[col, "readmitted"]].copy()
        temp["diagnosis_category"] = temp[col].apply(diagnosis_category)
        grouped = temp.groupby("diagnosis_category", dropna=False).agg(
            encounters=("readmitted", "size"),
            early_readmissions=("readmitted", lambda s: int((s == "<30").sum())),
            late_readmissions=("readmitted", lambda s: int((s == ">30").sum())),
            no_readmissions=("readmitted", lambda s: int((s == "NO").sum()))
        ).reset_index()
        grouped["early_readmission_rate_pct"] = (
            grouped["early_readmissions"] / grouped["encounters"] * 100
        ).round(2)
        grouped.insert(0, "diagnosis_column", col)
        diagnosis_rows.append(grouped)
    if diagnosis_rows:
        pd.concat(diagnosis_rows, ignore_index=True).to_csv(
            OUTPUT_DIR / "diagnosis_readmission_analysis.csv", index=False
        )
    # NOVELTY 6: Medication-related readmission analysis.
    medication_cols = [
        c for c in df.columns
        if c in {
            "metformin", "repaglinide", "nateglinide", "chlorpropamide",
            "glimepiride", "acetohexamide", "glipizide", "glyburide",
            "tolbutamide", "pioglitazone", "rosiglitazone", "acarbose",
            "miglitol", "troglitazone", "tolazamide", "examide",
            "citoglipton", "insulin", "glyburide-metformin",
            "glipizide-metformin", "glimepiride-pioglitazone",
            "metformin-rosiglitazone", "metformin-pioglitazone"
        }
    ]
    medication_rows = []
    for col in medication_cols:
        temp = df[[col, "readmitted"]].copy()
        temp[col] = temp[col].replace("?", "Unknown").fillna("Unknown").astype(str)
        for status, part in temp.groupby(col):
            medication_rows.append({
                "medication": col,
                "status": status,
                "encounters": int(len(part)),
                "early_readmissions": int((part["readmitted"] == "<30").sum()),
                "early_readmission_rate_pct": round(
                    float((part["readmitted"] == "<30").mean() * 100), 2
                )
            })
    pd.DataFrame(medication_rows).to_csv(
        OUTPUT_DIR / "medication_readmission_analysis.csv", index=False
    )
    # Save the model bundle consumed by Flask.
    bundle = {
        "preprocessor": preprocessor,
        "model": model,
        "feature_columns": feature_columns,
        "age_map": AGE_MAP,
        "target_map": TARGET_MAP,
        "class_names": CLASS_NAMES,
        "risk_thresholds": risk_thresholds,
        "diagnosis_category_version": "ICD-9 broad numeric chapter ranges"
    }
    joblib.dump(bundle, MODEL_PATH)
    print("\nTRAINING COMPLETE")
    print("Training records:", len(train_idx))
    print("Testing records:", len(test_idx))
    print("Patient overlap:", len(overlap))
    print("Overall metrics:", overall_metrics)
    print("Model saved:", MODEL_PATH)
    print("Analysis CSV files saved in:", OUTPUT_DIR)
if __name__ == "__main__":
    main()
