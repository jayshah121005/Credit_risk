
from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import joblib
import json
import numpy as np
from pathlib import Path
from scipy.special import expit
from xgboost import XGBClassifier
from contextlib import asynccontextmanager
from fastapi.staticfiles import StaticFiles

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "portable_model"

ml_model = {}


@asynccontextmanager
async def lifespan(app: FastAPI):

    # Load model information
    with open(MODEL_DIR / "metadata.json", "r") as f:
        metadata = json.load(f)

    ml_model["threshold"] = metadata["threshold"]
    ml_model["models"] = []

    # Load all five portable models
    for item in metadata["calibration"]:

        number = item["model"]

        preprocessor = joblib.load(
            MODEL_DIR / f"preprocessor_{number}.pkl"
        )

        classifier = XGBClassifier()
        classifier.load_model(
            str(MODEL_DIR / f"xgboost_{number}.json")
        )

        ml_model["models"].append({
            "preprocessor": preprocessor,
            "classifier": classifier,
            "a": item["a"],
            "b": item["b"]
        })

    print("PORTABLE CREDIT RISK MODEL LOADED!")
    print("Threshold:", ml_model["threshold"])

    yield

    ml_model.clear()


app = FastAPI(lifespan=lifespan)


class LoanApplication(BaseModel):
    person_age: int
    person_income: float
    person_home_ownership: str
    person_emp_length: float
    loan_intent: str
    loan_grade: str
    loan_amnt: float
    loan_int_rate: float
    loan_percent_income: float
    cb_person_default_on_file: str
    cb_person_cred_hist_length: int


@app.post("/predict")
def predict(data: LoanApplication):

    input_df = pd.DataFrame([data.model_dump()])

    calibrated_probabilities = []

    for model in ml_model["models"]:

        transformed_data = model["preprocessor"].transform(input_df)

        raw_probability = model["classifier"].predict_proba(
            transformed_data
        )[:, 1][0]

        calibrated_probability = expit(
            -(model["a"] * raw_probability + model["b"])
        )

        calibrated_probabilities.append(calibrated_probability)

    probability = float(np.mean(calibrated_probabilities))

    threshold = float(ml_model["threshold"])

    prediction = int(probability >= threshold)

    return {
        "default_probability": probability,
        "default_prediction": prediction,
        "threshold": threshold,
        "Result": "High Risk" if prediction == 1 else "Low Risk"
    }


app.mount(
    "/",
    StaticFiles(directory=str(BASE_DIR / "static"), html=True),
    name="static"
)
