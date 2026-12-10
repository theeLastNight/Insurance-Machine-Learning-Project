 <div align="center">

# 🏥 Insurance Cost Prediction

### Predicting Medical Insurance Charges with Machine Learning

<p>
  <img src="https://img.shields.io/badge/Python-3.x-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/Scikit--learn-Machine_Learning-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="Scikit-learn">
  <img src="https://img.shields.io/badge/Streamlit-Web_App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit">
  <img src="https://img.shields.io/badge/Project-Educational-2EA44F?style=for-the-badge" alt="Educational project">
</p>

**An end-to-end regression project that estimates medical insurance charges from personal and demographic features.**

</div>

---

## 📌 About the Project

The goal of this project is to build a machine learning model that predicts medical insurance charges using information about an individual.

The project covers the main stages of a machine learning workflow: data exploration, preprocessing, model training, evaluation, model saving, and a simple web application built with Streamlit.

> **Note:** This is an educational project. Its predictions are estimates based on the dataset and are not real insurance quotes or professional pricing decisions.

## 📊 Dataset

**Dataset:** [Medical Cost Personal Dataset](https://www.kaggle.com/datasets/mirichoi0218/insurance)

The original dataset contains 1,338 records and 7 columns. One duplicate record was removed, leaving 1,337 records for the project.

| Column | Description |
|---|---|
| `age` | Age of the individual |
| `sex` | Sex recorded in the dataset |
| `bmi` | Body Mass Index |
| `children` | Number of children |
| `smoker` | Smoking status |
| `region` | Residential region |
| `charges` | Medical insurance charges (**target**) |

## 🧰 Tools & Technologies

| Tool | Purpose |
|---|---|
| Python | Main programming language |
| Pandas | Data handling and analysis |
| NumPy | Numerical operations |
| Scikit-learn | Preprocessing, model training, and evaluation |
| Matplotlib & Seaborn | Data visualization |
| Joblib | Saving and loading the trained model |
| Streamlit | Interactive web application |

## 🔄 Project Workflow

| Step | Description |
|---:|---|
| 01 | Data collection and understanding |
| 02 | Data quality checks and duplicate removal |
| 03 | Exploratory Data Analysis (EDA) |
| 04 | Data preprocessing |
| 05 | Feature engineering and train-test split |
| 06 | Baseline model: Linear Regression |
| 07 | Random Forest model training |
| 08 | Hyperparameter tuning with cross-validation |
| 09 | Model evaluation and error analysis |
| 10 | Feature importance and permutation importance |
| 11 | Model serialization with Joblib |
| 12 | Deployment with Streamlit |

## 🤖 Models & Results

Two regression models were evaluated on the same held-out test set.

| Model | MAE ↓ | RMSE ↓ | R² ↑ |
|---|---:|---:|---:|
| Linear Regression | 4,177.05 | 5,956.34 | 0.8069 |
| **Tuned Random Forest** | **2,388.85** | **4,217.72** | **0.9032** |

<blockquote>
  <strong>🏆 Selected model: Tuned Random Forest Regressor</strong>

  It achieved lower MAE and RMSE, and a higher R² score than Linear Regression on this test split.
</blockquote>

**Final Random Forest configuration**

| Parameter | Value |
|---|---:|
| `n_estimators` | 300 |
| `max_depth` | 5 |
| `min_samples_leaf` | 5 |
| `max_features` | 6 |
| `random_state` | 42 |

### Feature Importance

The model's feature-importance analysis identified `smoker_yes` as the most influential feature, followed by BMI and age.

Feature importance describes how the fitted model uses features; it does not prove causation.

## 🖥️ Streamlit Application

The project includes a web interface where users can enter the six input features and receive a medical insurance cost prediction.

**Application screenshot:**

Add a screenshot of the running Streamlit app here.

For example, save a screenshot as `values/app-preview.png`:

```markdown
![Streamlit application preview](values/app-preview.png)
```

## ⚙️ Project Structure

```text
Insurance-Machine-Learning-Project/
│
├── data/
│   └── raw/
│       └── insurance.csv
│
├── models/
│   └── insurance_model.joblib
│
├── notebooks/
│   └── theFirst.py
│
├── src/
│   ├── 1_preprocessing.py
│   ├── 2_model_serialization.py
│   ├── 3_model_loading.py
│   └── 4_app.py
│
├── values/
│   ├── Best_Model.png
│   ├── LinearReggresion.png
│   ├── chart-bar.png
│   ├── random_forest_5depth.png
│   └── random_forest_maxdepth.png
│
├── .gitignore
├── README.md
└── requirements.txt
```

**Note:** The `models/` directory and its `.joblib` file are generated locally when the model-training script is executed. They are excluded from GitHub.

## 🚀 Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/theeLastNight/Insurance-Machine-Learning-Project.git

cd Insurance-Machine-Learning-Project
```

### 2. Install the dependencies

```bash
python -m pip install -r requirements.txt
```

### 3. Train and save the model

The trained model is not included in this repository. Run the following command to train the model and generate the required file:

```bash
python src/2_model_serialization.py
```

This script will:

- Load the insurance dataset.
- Remove duplicate records.
- Build the preprocessing and Random Forest pipeline.
- Train the model.
- Save the trained pipeline to `models/insurance_model.joblib`.

### 4. Run the Streamlit application

```bash
python -m streamlit run src/4_app.py
```

Streamlit will provide a local URL in the terminal. Open that URL in your browser to use the application.

## 📈 Evaluation Notes

- MAE represents the average absolute prediction error.
- RMSE gives larger errors more weight than MAE.
- R² measures how much of the target variation is explained by the model relative to a mean-prediction baseline.
- The reported metrics are specific to this dataset split; results may differ with another split or dataset.

## ⚠️ Disclaimer

This project was created for learning and portfolio purposes only. The dataset is limited, and the model should not be used to make real insurance, medical, or financial decisions.

---

<div align="center">

**Built as a hands-on Machine Learning project.**

</div>