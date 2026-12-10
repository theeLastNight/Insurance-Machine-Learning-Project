# Load trained model
import joblib
import pandas as pd


model = joblib.load("./models/insurance_model.joblib")

print("Model loaded successfully!")
print("--------------------------------------------------------------------------")



new_person = pd.DataFrame([{
    "age": 35,
    "sex": "male",
    "bmi": 28.5,
    "children": 2,
    "smoker": "yes",
    "region": "southeast"
}])

predicted_charge = model.predict(new_person)

print("Predicted Insurance Charge:", predicted_charge[0])