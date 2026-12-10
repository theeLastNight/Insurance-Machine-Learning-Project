import joblib
import os
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler


# Create models directory
os.makedirs("./models", exist_ok=True)


df = pd.read_csv("./data/raw/insurance.csv")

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
    "./models/insurance_model.joblib"
)

print("Model saved successfully!")