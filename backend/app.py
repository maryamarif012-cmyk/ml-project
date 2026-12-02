
from flask import Flask, request, jsonify
from flask_cors import CORS
from pathlib import Path
import pandas as pd
import numpy as np
import joblib
import json

# ==========================================
# FLASK CONFIGURATION
# ==========================================

app = Flask(__name__)
CORS(app)

ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = ROOT / "backend" / "models" / "model_bundle.joblib"
DATA_PATH = ROOT / "data" / "diabetic_data.csv"
OUTPUT_DIR = ROOT / "outputs"

# Dataset cache
DATA_CACHE = None


# ==========================================
# LOAD TRAINED MODEL
# ==========================================

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        "Trained model not found. Run python train_model.py first."
    )

bundle = joblib.load(MODEL_PATH)

preprocessor = bundle["preprocessor"]
model = bundle["model"]

feature_columns = bundle["feature_columns"]
age_map = bundle["age_map"]

class_names = {
    int(key): value
    for key, value in bundle["class_names"].items()
}

risk_thresholds = bundle["risk_thresholds"]

print("Model loaded successfully!")


# ==========================================
# LOAD DATASET
# ==========================================

def get_dataset():

    global DATA_CACHE

    if DATA_CACHE is None:

        if not DATA_PATH.exists():
            raise FileNotFoundError("diabetic_data.csv was not found.")

        DATA_CACHE = pd.read_csv(
            DATA_PATH,
            low_memory=False
        )

        print("Dataset loaded successfully!")
        print("Dataset shape:", DATA_CACHE.shape)

    return DATA_CACHE


# ==========================================
# DATA PREPROCESSING
# ==========================================

def prepare_patient_data(data):

    missing = [
        col for col in feature_columns
        if col not in data
    ]

    if missing:
        raise ValueError(
            "Missing required fields: " + ", ".join(missing)
        )

    X = pd.DataFrame(
        [{col: data[col] for col in feature_columns}],
        columns=feature_columns
    )

    X = X.replace("?", np.nan)

    # Convert age category
    X["age"] = X["age"].map(age_map)

    if X["age"].isna().any():
        raise ValueError("Invalid age category.")

    # Match training preprocessing
    for col in X.columns:

        if X[col].dtype == "object":
            X[col] = X[col].fillna("Unknown").astype(str)

        else:
            X[col] = pd.to_numeric(
                X[col], errors="coerce"
            )

    return X


# ==========================================
# RISK CLASSIFICATION
# ==========================================

def classify_risk(probability):

    low_threshold = risk_thresholds[0]
    moderate_threshold = risk_thresholds[1]

    if probability < low_threshold:
        return "Low"

    elif probability < moderate_threshold:
        return "Moderate"

    return "High"


# ==========================================
# DIAGNOSIS CODE NORMALIZATION
# ==========================================

def normalize_diagnosis_code(code):

    if code is None:
        return None

    code = str(code).strip()

    if code in ("", "?", "Unknown", "nan", "None"):
        return None

    return code


# ==========================================
# ICD-9 DIAGNOSIS CATEGORY
# ==========================================

def get_diagnosis_category(code):
    """Use the same ICD-9 category labels as train_model.py."""
    if code is None:
        return "Unknown"

    code = str(code).strip().upper()
    if code in ("", "?", "UNKNOWN", "NAN", "NONE"):
        return "Unknown"

    # Match the normalization used by the training script.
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


# ==========================================
# CALCULATE EARLY READMISSION RATE
# ==========================================

def calculate_early_readmission_rate(matching_rows):

    total_encounters = len(matching_rows)

    if total_encounters == 0:

        return {
            "early_readmission_rate_pct": None,
            "encounter_count": 0,
            "early_readmission_count": 0
        }

    readmitted_values = (
        matching_rows["readmitted"]
        .astype(str)
        .str.strip()
    )

    early_count = int(
        (readmitted_values == "<30").sum()
    )

    rate = (
        early_count / total_encounters
    ) * 100

    return {
        "early_readmission_rate_pct": round(rate, 2),
        "encounter_count": int(total_encounters),
        "early_readmission_count": early_count
    }


# ==========================================
# NOVELTY 5:
# DIAGNOSIS-BASED READMISSION ANALYSIS
# ==========================================

def analyze_patient_diagnoses(patient_data):
    """Return historical category rates from the generated analysis CSV.

    Each entered diagnosis is matched to its corresponding input column
    (diag_1, diag_2, or diag_3), just as in train_model.py.
    """
    diagnosis_file = OUTPUT_DIR / "diagnosis_readmission_analysis.csv"

    if not diagnosis_file.exists():
        raise FileNotFoundError(
            "Diagnosis analysis CSV not found. Run python train_model.py first."
        )

    diagnosis_df = pd.read_csv(diagnosis_file)
    required_columns = {
        "diagnosis_column", "diagnosis_category", "encounters",
        "early_readmissions", "early_readmission_rate_pct"
    }
    missing_columns = required_columns - set(diagnosis_df.columns)
    if missing_columns:
        raise ValueError(
            "Diagnosis analysis CSV is missing columns: "
            + ", ".join(sorted(missing_columns))
        )

    results = []
    for column in ["diag_1", "diag_2", "diag_3"]:
        code = normalize_diagnosis_code(patient_data.get(column))
        if not code:
            continue

        category = get_diagnosis_category(code)
        matching_row = diagnosis_df[
            (diagnosis_df["diagnosis_column"].astype(str).str.strip() == column)
            & (diagnosis_df["diagnosis_category"].astype(str).str.strip() == category)
        ]

        if matching_row.empty:
            results.append({
                "code": code,
                "column": column,
                "category": category,
                "early_readmission_rate_pct": None,
                "encounter_count": 0,
                "early_readmission_count": 0
            })
            continue

        row = matching_row.iloc[0]
        results.append({
            "code": code,
            "column": column,
            "category": category,
            "early_readmission_rate_pct": float(row["early_readmission_rate_pct"]),
            "encounter_count": int(row["encounters"]),
            "early_readmission_count": int(row["early_readmissions"])
        })

    return results


# ==========================================
# NOVELTY 6:
# MEDICATION-RELATED READMISSION ANALYSIS
# ==========================================

def analyze_patient_medications(patient_data):

    df = get_dataset()

    medication_columns = [
        "insulin",
        "metformin",
        "glipizide",
        "glyburide",
        "glimepiride",
        "pioglitazone",
        "change",
        "diabetesMed"
    ]

    results = []

    for column in medication_columns:

        if column not in df.columns:
            continue

        patient_status = patient_data.get(column)

        if patient_status is None:
            continue

        patient_status = str(patient_status).strip()

        if patient_status in ("", "?", "Unknown", "None"):
            continue

        # Compare the patient's selected status with
        # the corresponding medication column.
        dataset_status = (
            df[column]
            .fillna("Unknown")
            .astype(str)
            .str.strip()
        )

        matching_rows = df.loc[
            dataset_status == patient_status
        ]

        statistics = calculate_early_readmission_rate(
            matching_rows
        )

        # Make medication names readable
        display_name = {
            "insulin": "Insulin",
            "metformin": "Metformin",
            "glipizide": "Glipizide",
            "glyburide": "Glyburide",
            "glimepiride": "Glimepiride",
            "pioglitazone": "Pioglitazone",
            "change": "Medication Changed",
            "diabetesMed": "Diabetes Medication Prescribed"
        }.get(column, column)

        results.append({

            "medication": (
                f"{display_name}: {patient_status}"
            ),

            "column": column,

            "patient_status": patient_status,

            **statistics

        })

    return results


# ==========================================
# HEALTH API
# ==========================================

@app.route("/api/health", methods=["GET"])
def health():

    return jsonify({

        "status": "ok",

        "model_loaded": True,

        "prediction_classes": list(
            class_names.values()
        )

    })


# ==========================================
# SAMPLE PATIENT API
# ==========================================

@app.route("/api/sample", methods=["GET"])
def sample():

    try:

        df = get_dataset()

        if df.empty:
            return jsonify({
                "error": "Dataset is empty."
            }), 404

        features = df.drop(
            columns=[
                "encounter_id",
                "patient_nbr",
                "weight",
                "payer_code",
                "readmitted"
            ],
            errors="ignore"
        ).iloc[0].to_dict()

        cleaned_features = {}

        for key, value in features.items():

            if pd.isna(value) or value == "?":
                cleaned_features[key] = "Unknown"

            elif hasattr(value, "item"):
                cleaned_features[key] = value.item()

            else:
                cleaned_features[key] = value

        return jsonify(cleaned_features)

    except Exception:

        app.logger.exception("Sample API failed")

        return jsonify({
            "error": "Could not load sample patient data."
        }), 500


# ==========================================
# THREE-CLASS PREDICTION API
# ==========================================

@app.route("/api/predict", methods=["POST"])
def predict():

    data = request.get_json(silent=True)

    if not isinstance(data, dict):

        return jsonify({
            "error": "Send patient data as a JSON object."
        }), 400

    try:

        # Prepare patient features
        X = prepare_patient_data(data)

        # Apply preprocessing
        X_processed = preprocessor.transform(X)

        # Get probabilities in the model's class order
        probabilities = model.predict_proba(
            X_processed
        )[0]

        model_classes = getattr(
            model,
            "classes_",
            np.arange(len(probabilities))
        )

        # Map class IDs to probabilities
        probability_by_class = {
            int(class_id): float(probability)
            for class_id, probability
            in zip(model_classes, probabilities)
        }

        # Predicted class
        predicted_index = int(
            np.argmax(probabilities)
        )

        predicted_class = int(
            model_classes[predicted_index]
        )

        predicted_class_name = class_names[
            predicted_class
        ]

        # Identify no-readmission class
        no_readmission_class = next(
            (
                class_id
                for class_id, name in class_names.items()
                if "no readmission" in name.lower()
            ),
            0
        )

        # Probability of any readmission
        any_readmission_probability = sum(
            probability
            for class_id, probability
            in probability_by_class.items()
            if class_id != no_readmission_class
        )

        # Three-level risk
        risk_level = classify_risk(
            any_readmission_probability
        )

        class_probability_response = {
            class_names[class_id]: round(probability, 4)
            for class_id, probability
            in probability_by_class.items()
        }

        # Identify early and late classes by their names
        early_probability = 0.0
        late_probability = 0.0
        no_readmission_probability = 0.0

        for class_id, probability in probability_by_class.items():

            name = class_names[class_id].lower()

            if "no readmission" in name:
                no_readmission_probability = probability

            elif "early" in name:
                early_probability = probability

            elif "late" in name:
                late_probability = probability

        return jsonify({

            "predicted_class": predicted_class,

            "predicted_class_name": predicted_class_name,

            "class_probabilities": class_probability_response,

            "no_readmission_probability": round(
                no_readmission_probability, 4
            ),

            "late_readmission_probability": round(
                late_probability, 4
            ),

            "early_readmission_probability": round(
                early_probability, 4
            ),

            "any_readmission_probability": round(
                any_readmission_probability, 4
            ),

            "risk_level": risk_level,

            "risk_thresholds": {

                "low_upper_bound": round(
                    float(risk_thresholds[0]), 4
                ),

                "moderate_upper_bound": round(
                    float(risk_thresholds[1]), 4
                )

            },

            "notice": (
                "Experimental research output, not a clinical diagnosis. "
                "Risk levels use training-set probability tertiles "
                "and are not clinically validated."
            )

        })

    except (ValueError, TypeError) as exc:

        return jsonify({
            "error": str(exc)
        }), 400

    except Exception:

        app.logger.exception("Prediction failed")

        return jsonify({
            "error": "Prediction failed due to an internal server error."
        }), 500


# ==========================================
# PATIENT-SPECIFIC ANALYSIS API
# ==========================================

@app.route("/api/patient-analysis", methods=["POST"])
def patient_analysis():

    data = request.get_json(silent=True)

    if not isinstance(data, dict):

        return jsonify({
            "error": "Send patient information as a JSON object."
        }), 400

    try:

        # Novelty 5: Diagnosis analysis
        diagnosis_results = analyze_patient_diagnoses(
            data
        )

        # Novelty 6: Medication analysis
        medication_results = analyze_patient_medications(
            data
        )

        return jsonify({

            "diagnoses": diagnosis_results,

            "medications": medication_results,

            "analysis_note": (
                "Historical early readmission rates are calculated "
                "from matching encounters in the dataset. "
                "These are associations, not causal effects."
            )

        })

    except FileNotFoundError as exc:

        return jsonify({
            "error": str(exc)
        }), 404

    except (ValueError, TypeError) as exc:

        return jsonify({
            "error": str(exc)
        }), 400

    except Exception:

        app.logger.exception(
            "Patient-specific analysis failed"
        )

        return jsonify({
            "error": "Could not calculate patient-specific analysis."
        }), 500


# ==========================================
# OVERALL RESEARCH ANALYSIS API
# ==========================================

@app.route("/api/analysis/summary", methods=["GET"])
def analysis_summary():

    result = {}

    files = {

        "age_groups": "age_group_metrics.csv",

        "diagnoses": "diagnosis_readmission_analysis.csv",

        "medications": "medication_readmission_analysis.csv",

        "risk": "risk_classification.csv",

        "classification_report":
            "three_class_classification_report.csv",

        "confusion_matrix": "confusion_matrix.csv"

    }

    for key, filename in files.items():

        path = OUTPUT_DIR / filename

        if path.exists():

            df = pd.read_csv(path)

            df = df.replace({
                np.nan: None
            })

            result[key] = df.to_dict(
                orient="records"
            )

        else:

            result[key] = []

    # Overall model evaluation
    metrics_path = OUTPUT_DIR / "overall_metrics.json"

    if metrics_path.exists():

        with open(metrics_path, "r") as file:

            result["overall_metrics"] = json.load(file)

    else:

        result["overall_metrics"] = {}

    return jsonify(result)


# ==========================================
# START FLASK SERVER
# ==========================================

if __name__ == "__main__":

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True
    )
