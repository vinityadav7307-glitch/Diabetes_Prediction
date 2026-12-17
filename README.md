# Diabetes Risk Explorer
### Diabetes Risk Prediction and Explainable AI Using Machine Learning

Diabetes Risk Explorer is an end-to-end machine learning project that estimates diabetes risk from eight routine health and demographic inputs. It combines a trained and calibrated machine learning model with an interactive Streamlit dashboard, model-performance visualizations, explainability outputs, and an optional FastAPI backend.

> **Important medical disclaimer**
>
> This project is for educational and demonstration purposes only. It is not a medical device, is not a diagnostic system, and has not been clinically validated. Its output is a statistical estimate learned from one partly synthetic dataset; it is not a diagnosis and must not be used to make health or treatment decisions. Anyone concerned about their health should consult a qualified healthcare professional. Diabetes is diagnosed using appropriate clinical assessment and laboratory tests.

---

## 1. Problem Statement

Diabetes is a major health concern, and understanding the factors associated with diabetes can support awareness and further study. The project explores how machine learning can learn patterns from health-related data and estimate the likelihood of a diabetes-positive outcome.

The goal is to build an accessible application that accepts selected health and demographic information, produces a probability-based risk estimate, and communicates model behaviour and limitations clearly.

## 2. Project Objectives

- Explore and understand the available diabetes dataset.
- Clean and preprocess records before model development.
- Prevent data leakage by separating original records into training, validation, and test sets.
- Train and compare machine learning classification models.
- Tune and calibrate the selected model.
- Evaluate performance using metrics beyond accuracy.
- Explain model behaviour through feature-importance and SHAP analyses.
- Build an interactive Streamlit dashboard for risk estimation and model exploration.
- Provide an optional locally run FastAPI prediction service.

## 3. Application Features

- **Risk estimation:** accepts eight input features and returns an estimated probability.
- **Risk categories:** displays low, moderate, high, or very high risk bands.
- **Prediction threshold:** shows the predicted class relative to the selected decision threshold.
- **Input warnings:** flags values outside the model's observed training ranges.
- **Model performance:** presents evaluation results and visualizations.
- **Explainability:** includes feature-importance and SHAP-based analysis.
- **Data exploration:** provides dataset-related charts and summaries.
- **API support:** optional FastAPI endpoints for single and batch predictions.

### Model input features

| Feature | Description |
|---|---|
| Gender | Gender category supported by the dataset |
| Age | Age of the individual |
| Hypertension | Whether hypertension is present |
| Heart disease | Whether heart disease is present |
| Smoking history | Recorded smoking-history category |
| BMI | Body Mass Index |
| HbA1c level | Recorded HbA1c measurement |
| Blood glucose level | Recorded blood glucose measurement |

The model supports the categories and numeric limits documented in `models/final/model_card.json`. Inputs accepted by the application are not necessarily equally reliable: values outside the training ranges may trigger warnings.

## 4. Technology Stack

| Area | Technologies |
|---|---|
| Programming language | Python |
| Data handling | Pandas, NumPy |
| Machine learning | Scikit-learn |
| Model explainability | SHAP and feature-importance analysis |
| Dashboard | Streamlit |
| Backend API | FastAPI |
| API validation | Pydantic |
| Model persistence | Joblib |
| Development and analysis | Jupyter Notebook |
| Testing | Pytest |

## 5. Machine Learning Workflow

The project follows an end-to-end workflow:

1. **Data exploration:** inspect dataset structure, feature distributions, class balance, and relationships.
2. **Data cleaning:** remove duplicate records and handle unsuitable records/categories as documented in the cleaning report.
3. **Preprocessing:** prepare numerical and categorical features for model training.
4. **Data splitting:** split original records into stratified training, validation, and test sets. Synthetic records are kept separate from the original-only evaluation data.
5. **Model comparison:** compare multiple classification algorithms and training setups.
6. **Hyperparameter tuning:** use cross-validation and randomized search to select model settings.
7. **Calibration and threshold selection:** calibrate probability estimates and select the decision threshold using validation data.
8. **Evaluation:** evaluate the selected model on the held-out original-only test set.
9. **Explainability:** examine feature importance, SHAP summaries, and prediction-level explanations.
10. **Deployment interface:** connect the saved model to the Streamlit application and optional API.

See `docs/FINAL_REPORT.md`, `docs/ARCHITECTURE.md`, and the reports directory for the detailed methodology and supporting results.

## 6. Model and Evaluation Results

The saved model is a **RandomForestClassifier** using one-hot-encoded base features, with isotonic probability calibration. The model card identifies its version as `1.0.0`.

The following results are reported for the held-out original-only test set:

| Metric | Test result |
|---|---:|
| Accuracy | 94.74% |
| Precision | 64.16% |
| Recall (Sensitivity) | 91.35% |
| Specificity | 95.06% |
| F1-score | 75.38% |
| ROC-AUC | 0.9878 |
| PR-AUC | 0.9250 |
| Brier score | 0.0186 |

These values describe performance on this particular test dataset only. They must not be interpreted as clinical accuracy or as evidence of performance on a real-world population.

## 7. Project Structure

```text
Diabetes_Prediction_Complete_Project/
│
├── app/
│   ├── streamlit_app.py
│   ├── ui.py
│   └── views/
│       ├── home.py
│       ├── predict.py
│       ├── performance.py
│       ├── explorer.py
│       ├── about.py
│       └── project.py
│
├── api/
│   ├── main.py
│   ├── middleware.py
│   └── export_openapi.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│   └── final/
│       ├── diabetes_risk_model.joblib
│       └── model_card.json
│
├── notebooks/
│   └── 01_data_exploration.ipynb ... 07_final_prediction_demo.ipynb
│
├── reports/
│   ├── figures/
│   └── evaluation and analysis reports
│
├── src/
│   └── data processing, training, evaluation and inference scripts
│
├── tests/
│
├── docs/
│   ├── API.md
│   ├── ARCHITECTURE.md
│   ├── DEPLOYMENT.md
│   └── FINAL_REPORT.md
│
├── requirements.txt
├── requirements-api.txt
├── requirements-dev.txt
├── requirements-notebooks.txt
└── run_app.py
```

## 8. Installation and Setup

### Prerequisites

- Python 3.12 or newer (Python 3.13 is the model's recorded environment).
- Git, if cloning the repository.
- A code editor such as Visual Studio Code.

### Step 1: Clone the repository

```bash
git clone <your-repository-url>
cd Diabetes_Prediction_Complete_Project
```

Replace `<your-repository-url>` with your actual GitHub repository URL.

### Step 2: Create a virtual environment

**Windows (PowerShell):**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**Windows (Command Prompt):**

```cmd
python -m venv .venv
.venv\Scripts\activate
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Step 3: Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Step 4: Check the project and model

Run this command from the project root:

```bash
python run_app.py --check
```

### Step 5: Start the Streamlit application

```bash
python run_app.py
```

Alternatively, run Streamlit directly:

```bash
streamlit run app/streamlit_app.py
```

Open the local URL printed in the terminal (usually `http://localhost:8501`).

## 9. Running the Optional FastAPI Backend

The API is optional; the Streamlit application loads and uses the model directly.

Install API dependencies:

```bash
pip install -r requirements-api.txt
```

Start the API locally:

```bash
python run_app.py --api
```

Open the interactive API documentation at:

```text
http://127.0.0.1:8000/docs
```

### Main API endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | Service information |
| GET | `/health` | Service and model status |
| GET | `/model-info` | Model schema, metrics, and limitations |
| POST | `/predict` | Estimate risk for one input record |
| POST | `/predict/batch` | Estimate risk for multiple records |

**Security note:** the API does not include authentication or rate limiting. It is configured for local use and should not be exposed publicly without adding appropriate access controls and rate limiting.

## 10. Jupyter Notebooks

The project includes seven notebooks covering the main stages of the machine learning workflow:

1. Data exploration
2. Data preprocessing
3. Feature engineering and data splitting
4. Model training
5. Hyperparameter tuning
6. Model evaluation and explainability
7. Final prediction demonstration

Install notebook dependencies:

```bash
pip install -r requirements-notebooks.txt
```

Start Jupyter:

```bash
jupyter lab
```

Open the notebooks in the `notebooks/` directory and follow the sequence described in `notebooks/README.md`. The first two notebooks require the raw dataset; check the data instructions before running them.

## 11. Deployment

The Streamlit dashboard can be deployed using Streamlit Community Cloud.

1. Push the project to a GitHub repository.
2. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/).
3. Select **Create app** and connect the GitHub repository.
4. Set the main file path to:

   ```text
   app/streamlit_app.py
   ```

5. Select Python 3.12 or 3.13 in the deployment settings.
6. Deploy the application and test the pages and prediction workflow.

Refer to [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md) for the full deployment guide and checks.

> Deployment has not been performed as part of this project package. A live application URL should only be added here after the app has actually been deployed and tested.

## 12. Important Limitations

- The model was developed using one partly synthetic dataset; its results may not generalize to other populations.
- The dataset contains known data-quality and imputation artefacts.
- The blood glucose measurements appear to be non-fasting, limiting their clinical interpretation.
- Predicted probabilities have documented calibration limitations.
- Performance varies across age groups and smaller subgroups.
- The model supports only the gender categories recorded in its input schema.
- The system has not undergone clinical validation or prospective testing.

For the complete limitations and model details, refer to `models/final/model_card.json` and `docs/FINAL_REPORT.md`.

## 13. Responsible Use

This project demonstrates machine learning, model evaluation, explainability, and application development. It should be used for academic learning and demonstration only. It must not replace professional medical advice, laboratory testing, diagnosis, or treatment.

## 14. License and Dataset

No project license is specified in the supplied project files. Add a suitable `LICENSE` file if you intend to publish or permit reuse of the code.

The dataset's original source and redistribution terms are not documented in the project. Before making the repository public, verify that you have permission to redistribute the dataset. If permission is unclear, do not publish the raw dataset; follow the project's deployment guide for the files required by the application.

---

**Project:** Diabetes Risk Explorer  
**Domain:** Machine Learning | Healthcare Analytics | Explainable AI  
**Interface:** Streamlit  
**Optional Backend:** FastAPI
