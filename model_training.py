import numpy as np
import pandas as pd
import pickle
import warnings

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.ensemble import RandomForestClassifier
warnings.filterwarnings("ignore")
#Load Dataset
df = pd.read_csv("data/Churn_Modelling.csv")

#drop irrelevant columns
df = df.drop(["RowNumber", "CustomerId", "Surname"], axis=1)

#seperate features & target
X = df.drop("Exited", axis=1)
y = df["Exited"]

#Identify col types
cat_cols = ["Geography", "Gender"]
num_cols = ["Age", "Tenure", "Balance", "NumOfProducts",
            "HasCrCard", "IsActiveMember", "EstimatedSalary"]

#preprocessing pipeline
numeric_transformer = StandardScaler()
categorical_transformer = OneHotEncoder(handle_unknown="error", sparse_output=False)
preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, num_cols),
        ("cat", categorical_transformer, cat_cols)
    ]
)

#train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

#chooose model
models = {
    "LogisticRegression" : LogisticRegression(max_iter=300, random_state=42),
    "RandomForestClassifier": RandomForestClassifier(
        n_estimators=200, random_state=42, n_jobs=-1,
        max_depth=12, min_samples_leaf=2, min_samples_split=4)
}

results = {}
#end2endpipeline
for name, mdl in models.items():
    pipeline = Pipeline(
    [("preprocess", preprocessor),("model", mdl)])
    pipeline.fit(X_train, y_train)  #train pipeline
    y_pred = pipeline.predict(X_test)
    #some classifiers like lr n rf support predict proba
#Evaluate model
    if hasattr(pipeline, "predict_proba"):
        y_proba = pipeline.predict_proba(X_test)[:, 1]
    else:
        #decision_fun -> scale to [0,1] via minmax if needed
        try:
            scores = pipeline.decision_function(X_test)
            #simple min max to convert 0-1
            y_proba = (scores - scores.min()) / (scores.max() - scores.min())
        except Exception:
            y_proba = np.zeros_like(y_pred, dtyepe=float)

ac = accuracy_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
roc = roc_auc_score(y_test, y_proba)

results[name] = {
    "pipeline": pipeline,
    "accuracy" : ac,
    "f1_score" : f1,
    "roc_auc" : roc
}

print("Model performance")
print(f"Accuracy : {ac:.4f}")
print(f"F1 Score : {f1:.4f}")
print(f"ROC AUC Score : {roc:.4f}")

#pick best model by roc_auc n save it
best_name = max(results.keys(), key=lambda k: results[k]["roc_auc"])
best_pipeline = results[best_name]["pipeline"]

print(f"Best model selected: {best_name} (ROC-AUC = {results[best_name]['roc_auc']:.4f})")

#saving final model as pickle
with open("churn_model.pkl", "wb") as f:
    pickle.dump(best_pipeline, f)

print("\nModel saved as churn_model.pkl")