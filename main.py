from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import pickle

with open("churn_model.pkl", "rb") as f:
    model = pickle.load(f)

app = FastAPI(
    title="Customer Churn Prediction API",
    description="Predict whether a customer will churn using a trained ML model",
    version="1.0" 
)

class CustomerData(BaseModel):
    CreditScore : float
    Geography : str
    Gender : str
    Age : float
    Tenure : float
    Balance : float
    NumOfProducts : float
    HasCrCard : float
    IsActiveMember : float
    EstimatedSalary : float

@app.post("/predict")
def predict_churn(data: CustomerData):
    input_df = pd.DataFrame([data.dict()])
    churn_proba = model.predict_proba(input_df)[0][1]
    churn_label = model.predict(input_df)[0]

    return{
        "churn_probability": float(churn_proba),
        "churn_prediction": "Yes" if churn_label == 1 else "No"
    }

@app.get("/")
def home():
    return {"message": "Churn Prediction API is running!"}