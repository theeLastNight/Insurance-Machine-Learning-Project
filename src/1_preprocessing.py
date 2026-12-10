import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, RobustScaler
from sklearn.linear_model import LinearRegression, Ridge
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("./data/raw/insurance.csv")

# Remove duplicate rows
df = df.drop_duplicates()

# Separate Features and Target
X = df.drop("charges", axis=1)
y = df["charges"]

# print("X shape:", X.shape)
# print("y shape:", y.shape)


X_train , X_test , y_train , y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# print("X_train:", X_train.shape)
# print("X_test:", X_test.shape)
# print("y_train:", y_train.shape)
# print("y_test:", y_test.shape)



# Define feature groups
numerical_features = ["age", "bmi", "children"]
categorical_features = ["sex", "smoker", "region"]

# Define preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        ("num", RobustScaler(), numerical_features),
        ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), categorical_features)
    ]
)

# Learn transformations from training data
X_train_processed = preprocessor.fit_transform(X_train)

# Apply the same transformations to test data
X_test_processed = preprocessor.transform(X_test)

# print("X_train_processed:", X_train_processed.shape)
# print("X_test_processed:", X_test_processed.shape)


# print(preprocessor.get_feature_names_out())
# print("--------------------------------------------------------------------------")
# print(X_train_processed[:5])




# Create model
model = LinearRegression()

# Train model
model.fit(X_train_processed, y_train)

print("Model trained successfully!")
print("--------------------------------------------------------------------------")



# Predict on test data
y_pred = model.predict(X_test_processed)

# Compare actual and predicted values
results = pd.DataFrame({
    "Actual": y_test.values,
    "Predicted": y_pred
})

# print(results.head(10))



mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

# print("MAE:", mae)
# print("MSE:", mse)
# print("RMSE:", rmse)
# print("R2:", r2)




# Calculate residuals
residuals = y_test - y_pred

# Create error analysis DataFrame
error_analysis = pd.DataFrame({
    "Actual": y_test,
    "Predicted": y_pred,
    "Residual": residuals,
    "Absolute_Error": np.abs(residuals)
})

# print(error_analysis.head(10))




# Sort rows by absolute error
# largest_errors = error_analysis.sort_values(
#     by="Absolute_Error",
#     ascending=False
# )

# print(largest_errors.head(10))



# Get original test features for largest errors
# largest_errors_with_features = X_test.loc[
#     largest_errors.index
# ].join(largest_errors)

# print(
#     largest_errors_with_features[
#         ["age", "bmi", "smoker", "Actual",
#          "Predicted", "Absolute_Error"]
#     ].head(10)
# )




# Compare errors by smoker status
# smoker_error = error_analysis.join(X_test[["smoker"]])

# print(
#     smoker_error.groupby("smoker")["Absolute_Error"].mean()
# )




# plt.figure(figsize=(9, 5))

# sns.scatterplot(
#     x=y_pred,
#     y=residuals
# )

# plt.axhline(y=0, color="red", linestyle="--")

# plt.xlabel("Predicted Charges")
# plt.ylabel("Residuals")
# plt.title("Residuals vs Predicted")

# plt.show()



# y_train_pred = model.predict(X_train_processed)

# print("Train R2:", r2_score(y_train, y_train_pred))
# print("Test R2:", r2_score(y_test, y_pred))



# train_mae = mean_absolute_error(y_train, y_train_pred)
# test_mae = mean_absolute_error(y_test, y_pred)

# print("Train MAE:", train_mae)
# print("Test MAE:", test_mae)





# for alpha in [0.01, 0.1, 1, 10, 100]:
#     ridge = Ridge(alpha=alpha)
#     ridge.fit(X_train_processed, y_train)

#     pred = ridge.predict(X_test_processed)

    # print(
    #     f"Alpha: {alpha}|",
    #     f"MAE: {mean_absolute_error(y_test, pred):.2f}|",
    #     f"RMSE: {np.sqrt(mean_squared_error(y_test, pred)):.2f}|"
    # )
    
    
    
    
# rf_model = RandomForestRegressor(
#     n_estimators=200,
#     max_depth=None,
#     random_state=42
# )

# rf_model.fit(X_train_processed, y_train)

# rf_pred = rf_model.predict(X_test_processed)

# print("Random Forest MAE:", mean_absolute_error(y_test, rf_pred))

# print("Random Forest RMSE:", np.sqrt(mean_squared_error(y_test, rf_pred)))

# print("Random Forest R2:", r2_score(y_test, rf_pred))




# rf_train_pred = rf_model.predict(X_train_processed)

# print(
#     "Train R2:",
#     r2_score(y_train, rf_train_pred)
# )

# print(
#     "Test R2:",
#     r2_score(y_test, rf_pred)
# )




# rf_train_mae = mean_absolute_error(
#     y_train, rf_train_pred
# )

# rf_test_mae = mean_absolute_error(
#     y_test, rf_pred
# )

# print("Train MAE:", rf_train_mae)
# print("Test MAE:", rf_test_mae)





# start to improving our model
# for depth in [5, 10, 15 , 20 , 25]:
#     rf = RandomForestRegressor(
#         n_estimators=200,
#         max_depth=depth,
#         random_state=42
#     )

#     rf.fit(X_train_processed, y_train)

#     train_pred = rf.predict(X_train_processed)
#     test_pred = rf.predict(X_test_processed)

    # print(f"\nDepth: {depth}")
    # print("Train MAE:",
    #       mean_absolute_error(y_train, train_pred))
    # print("Test MAE:",
    #       mean_absolute_error(y_test, test_pred))
    
    
    
    

# for depth in [5, 10, 15, 20]:
#     rf = RandomForestRegressor(
#         n_estimators=200,
#         max_depth=depth,
#         random_state=42
#     )

#     scores = cross_val_score(
#         rf,
#         X_train_processed,
#         y_train,
#         cv=5,
#         scoring="neg_mean_absolute_error"
#     )

    # print(
    #     f"Depth: {depth} | "
    #     f"Average MAE: {-scores.mean():.2f}"
    # )
    
    
    
    

# for leaf in [1, 2, 5, 10]:
#     rf = RandomForestRegressor(
#         n_estimators=200,
#         max_depth=5,
#         min_samples_leaf=leaf,
#         random_state=42
#     )

#     scores = cross_val_score(
#         rf,
#         X_train_processed,
#         y_train,
#         cv=5,
#         scoring="neg_mean_absolute_error"
#     )

    # print(f"Leaf: {leaf} | MAE: {-scores.mean():.2f}")
    
    
    
    
    
# for features in [1, 2, 3, 4, 5, 6]:
#     rf = RandomForestRegressor(
#         n_estimators=200,
#         max_depth=5,
#         min_samples_leaf=5,
#         max_features=features,
#         random_state=42
#     )

#     scores = cross_val_score(
#         rf,
#         X_train_processed,
#         y_train,
#         cv=5,
#         scoring="neg_mean_absolute_error"
#     )

    # print(f"Features: {features} | MAE: {-scores.mean():.2f}")
    
    
    
    
    
    
# for n in [50, 100, 200, 300, 500]:
#     rf = RandomForestRegressor(
#         n_estimators=n,
#         max_depth=5,
#         min_samples_leaf=5,
#         max_features=6,
#         random_state=42
#     )

#     scores = cross_val_score(
#         rf,
#         X_train_processed,
#         y_train,
#         cv=5,
#         scoring="neg_mean_absolute_error"
#     )

    # print(f"Trees: {n} | MAE: {-scores.mean():.2f}")
    
    
    
    
    
    
    
best_rf = RandomForestRegressor(
    n_estimators=300,
    max_depth=5,
    min_samples_leaf=5,
    max_features=6,
    random_state=42
)

best_rf.fit(X_train_processed, y_train)

final_pred = best_rf.predict(X_test_processed)

# print("Final MAE:",
#       mean_absolute_error(y_test, final_pred))

# print("Final RMSE:",
#       np.sqrt(mean_squared_error(y_test, final_pred)))

# print("Final R2:",
#       r2_score(y_test, final_pred))






feature_names = preprocessor.get_feature_names_out()

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": best_rf.feature_importances_
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

# print(importance_df)







permutation_result = permutation_importance(
    best_rf,
    X_test_processed,
    y_test,
    n_repeats=10,
    random_state=42,
    scoring="neg_mean_absolute_error"
)

permutation_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": permutation_result.importances_mean,
    "Std": permutation_result.importances_std
})

permutation_df = permutation_df.sort_values(
    by="Importance",
    ascending=False
)

print(permutation_df)