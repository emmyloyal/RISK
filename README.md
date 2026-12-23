# AI-Powered Credit Risk Management

An end-to-end credit-default analysis and loan-risk prediction project built in Python. The Jupyter notebook explores the UCI Credit Card Default dataset, compares several machine learning classifiers, saves a trained model, and demonstrates deployment through a Streamlit web application.

## What the project does

The notebook:

1. Loads `UCI_Credit_Card.csv`.
2. Performs exploratory data analysis, including distributions, correlations, categorical comparisons, and a target-variable distribution.
3. Removes the `ID` column, separates features from the `default.payment.next.month` target, and splits the data into training and test sets.
4. Standardizes numeric features with `StandardScaler`.
5. Trains and compares five models:
   - Logistic Regression
   - Support Vector Machine
   - Gradient Boosting
   - K-Nearest Neighbors
   - XGBoost
6. Reports accuracy, classification metrics, and confusion matrices.
7. Saves a trained model and creates a Streamlit interface for applicant-risk predictions.

The target variable uses `1` for a predicted payment default and `0` for no default. The Streamlit app uses these labels to show whether an applicant is likely to repay or default.

## Dataset

The project uses the UCI Credit Card Default dataset with 30,000 records and 23 predictor variables. The input fields include:

- Credit limit
- Demographic attributes: sex, education, marriage status, and age
- Six months of repayment status
- Six monthly bill amounts
- Six monthly previous-payment amounts
- `default.payment.next.month`, the prediction target

Download `UCI_Credit_Card.csv` and place it in the project directory. The original dataset is commonly distributed under the name `UCI_Credit_Card.csv`.

## Project structure

```text
.
├── Ai powered credit risk management systems.ipynb
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation

Python 3.9 or newer is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
# Windows PowerShell:
# .venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

Place `UCI_Credit_Card.csv` in the project directory before running the notebook or training code.

## Run the notebook

Open `Ai powered credit risk management systems.ipynb` in Jupyter Notebook, JupyterLab, VS Code, or Google Colab.

For a local Jupyter setup:

```bash
jupyter notebook "Ai powered credit risk management systems.ipynb"
```

The notebook contains Colab-specific data and command paths beginning with `/content/` and shell commands beginning with `!`. When running locally, update the dataset path to `UCI_Credit_Card.csv` and run the Streamlit steps separately.

## Train and save the model

Run the notebook through the model-saving cell. The final model comparison loop should save:

- `loan_eligibility_model.pkl`, containing the trained classifier
- `loan_scaler.pkl`, containing the fitted `StandardScaler`

The Streamlit application loads both files and scales each applicant record before inference.

## Run the Streamlit app

After creating the model and scaler files:

```bash
streamlit run app.py
```

Open the local URL shown by Streamlit, enter applicant details, and submit the form.

## Notebook workflow explained

### Data loading and exploration

`pandas` loads the CSV and exposes the dataset shape, column names, data types, and summary statistics. `matplotlib` and `seaborn` visualize target distribution, correlations, feature distributions, outliers, and category/default relationships.

### Preprocessing

The notebook drops `ID` because it is an identifier rather than a predictive feature. It then:

- separates `X` (predictors) and `y` (`default.payment.next.month`);
- creates a stratified training/test split to preserve the target class balance;
- fits `StandardScaler` on training data only;
- applies the fitted scaler to test data.

### Model training

The notebook initially trains a 100-tree `RandomForestClassifier`. It later trains Logistic Regression, SVM, Gradient Boosting, K-Nearest Neighbors, and XGBoost with the same training split. Accuracy and classification reports are printed for every model, and confusion matrices show where each classifier misclassifies results.

### Deployment

`app.py` provides a local Streamlit interface that accepts the 23 predictor values, converts readable categories into dataset codes, applies the saved scaler, and calls the saved classifier. The code is intended for a demonstration; a production system would require authentication, input validation, monitoring, model-versioning, and governance controls.

## Responsible use

Credit-risk predictions can affect access to financial services. This project is for educational and research purposes and is not a final decision system. A real deployment should:

- audit data and model bias;
- comply with fair-lending and data-protection requirements;
- avoid high-impact decisions based only on an automated score;
- include human review and appeal processes;
- monitor calibration and performance across demographic groups;
- document model assumptions and limitations.
