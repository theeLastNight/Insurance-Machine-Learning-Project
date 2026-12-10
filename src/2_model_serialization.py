import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler
from pathlib import Path



# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "raw" / "insurance.csv"
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "insurance_model.joblib"

# Create models directory
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# Load dataset
df = pd.read_csv(DATA_PATH)

# Remove duplicates
df = df.drop_duplicates()

X = df.drop("charges", axis=1)
y = df["charges"]

numerical_features = ["age", "bmi", "children"]
categorical_features = ["sex", "smoker", "region"]

preprocessor = ColumnTransformer(
    transformers=[
        ("num", RobustScaler(), numerical_features),
        ("cat", OneHotEncoder(
            drop="first",
            handle_unknown="ignore"
        ), categorical_features)
    ]
)


best_rf = RandomForestRegressor(
    n_estimators=300,
    max_depth=5,
    min_samples_leaf=5,
    max_features=6,
    random_state=42
)

model_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", best_rf)
])

model_pipeline.fit(X, y)

print("Model trained successfully!")
print("--------------------------------------------------------------------------")



# Save trained pipeline
joblib.dump(
    model_pipeline,
    MODEL_PATH
)

print("Model saved successfully!")