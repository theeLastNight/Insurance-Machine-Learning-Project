import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
df = pd.read_csv("./data/raw/insurance.csv")
df = df.drop_duplicates()

features = [
    "age",
    "sex",
    "bmi",
    "children",
    "smoker",
    "region"
]

target = "charges"
X = df[features]
y = df[target]

# numerical columns
numerical_features = ["age", "bmi", "children", "charges"]
# BMI outliers
Q1 = df["bmi"].quantile(0.25)
Q3 = df["bmi"].quantile(0.75)
IQR = Q3 - Q1

bmi_outliers = df[
    (df["bmi"] < Q1 - 1.5 * IQR) |
    (df["bmi"] > Q3 + 1.5 * IQR)
]

# print("BMI Outliers:")
# print(bmi_outliers[["age", "bmi", "smoker", "charges"]])

# Charges outliers
Q1 = df["charges"].quantile(0.25)
Q3 = df["charges"].quantile(0.75)
IQR = Q3 - Q1

charges_outliers = df[
    (df["charges"] < Q1 - 1.5 * IQR) |
    (df["charges"] > Q3 + 1.5 * IQR)
]

# print("\nCharges Outliers:")
# print(charges_outliers[["age", "bmi", "smoker", "charges"]].head(15))

# plot histograms
df[numerical_features].hist(
    figsize=(12, 8),
    bins=30,
    edgecolor="black"
)

plt.suptitle("Distribution of Numerical Features")
plt.tight_layout()
plt.show()


df["charges"].plot(
    kind="hist",
    bins=30,
    density=True,
    alpha=0.4,
    edgecolor="black"
)

df["charges"].plot(
    kind="kde",
    linewidth=2
)

plt.title("Charges Distribution with KDE")
plt.xlabel("Charges")
plt.ylabel("Density")

plt.show()



# categorical features
categorical_features = ["sex", "smoker", "region"]

# create subplots
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

# plot countplots
for ax, column in zip(axes, categorical_features):

    sns.countplot(
        data=df,
        x=column,
        order=df[column].value_counts().index,
        ax=ax
    )

    ax.set_title(f"Distribution of {column}")
    ax.set_xlabel(column)
    ax.set_ylabel("Count")

plt.tight_layout()
plt.show()



sns.boxplot(
    data=df,
    x="smoker",
    y="charges"
)

plt.title("Charges by Smoking Status")
plt.xlabel("Smoker")
plt.ylabel("Charges")

plt.show()



fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# BMI vs Charges
sns.scatterplot(
    data=df,
    x="bmi",
    y="charges",
    alpha=0.6,
    ax=axes[0]
)

axes[0].set_title("BMI vs Charges")
axes[0].set_xlabel("BMI")
axes[0].set_ylabel("Charges")


# Age vs Charges
sns.scatterplot(
    data=df,
    x="age",
    y="charges",
    alpha=0.6,
    ax=axes[1]
)

axes[1].set_title("Age vs Charges")
axes[1].set_xlabel("Age")
axes[1].set_ylabel("Charges")


plt.tight_layout()
plt.show()


sns.boxplot(
    data=df,
    x="children",
    y="charges"
)

plt.title("Charges by Number of Children")
plt.xlabel("Children")
plt.ylabel("Charges")

plt.show()



sns.boxplot(
    data=df,
    x="region",
    y="charges"
)

plt.title("Charges by Region")
plt.xlabel("Region")
plt.ylabel("Charges")

plt.show()


correlation_matrix = df[numerical_features].corr()

print(correlation_matrix)

correlation_matrix = df.corr(numeric_only=True)
plt.figure(figsize=(8, 6))

sns.heatmap(
    correlation_matrix,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Correlation Heatmap")

plt.show()



df["smoker"] = df["smoker"].map({
    "no": 0,
    "yes": 1
})

df["sex"] = df["sex"].map({
    "female": 0,
    "male": 1
})

df = pd.get_dummies(
    df,
    columns=["region"],
    drop_first=True,
    dtype=int
)

print(df.head())
print(df.dtypes)




X = df.drop("charges", axis=1)
y = df["charges"]


print(X.shape)
print(y.shape)

print(X.head())
print(y.head())