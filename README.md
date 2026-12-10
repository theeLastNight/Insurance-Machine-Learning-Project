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
  <strong>🏆 Selected model: Tuned Random Forest Regressor</strong><br>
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

The model's feature-importance analysis identified `smoker_yes` as the most influential feature, followed by BMI and age. Feature importance describes how the fitted model uses features; it does not prove causation.

## 🖥️ Streamlit Application

The project includes a simple web interface where a user can enter the six input features and receive a model prediction.

**Application screenshot:** Add a screenshot of the running Streamlit app here.

For example, save a screenshot as `values/app-preview.png`, then replace this line with:

```markdown
![Streamlit application preview](values/app-preview.png)
```

## ⚙️ Project Structure

```text
Insurance/
├── data/
│   └── raw/
│       └── insurance.csv
├── models/
│   └── insurance_model.joblib
├── notebooks/
│   └── theFirst.py
├── src/
│   ├── 03_preprocessing.py
│   ├── 04_model_serialization.py
│   ├── 05_model_loading.py
│   └── 06_app.py
├── values/
│   └── charts and screenshots
├── .gitignore
├── README.md
└── requirements.txt
```

## 🚀 Getting Started

### 1. Clone the repository

Replace `YOUR_USERNAME` with your GitHub username:

```bash
git clone https://github.com/YOUR_USERNAME/Insurance.git
cd Insurance
```

### 2. Install the dependencies

```bash
python -m pip install -r requirements.txt
```

### 3. Make the trained model available

The Streamlit app expects the model file at:

```text
models/insurance_model.joblib
```

The model file is excluded from Git by the current `.gitignore`. Therefore, make sure the trained model file is available locally before starting the app. You can recreate it by running your model-serialization script with the working directory and file paths configured for your project structure.

### 4. Run the Streamlit app

From the project root:

```bash
streamlit run src/06_app.py
```

Streamlit will provide a local URL in the terminal. Open that URL in your browser.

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
