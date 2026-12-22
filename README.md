# CreditWise-Loan-System
End-to-end Machine Learning system that automates initial loan approval screening, balances default risk vs. customer retention, and provides explainable, bias-audited credit decisions.
# 🏦 CreditWise: Intelligent Loan Approval & Risk Assessment System

An end-to-end Machine Learning solution designed to automate initial credit risk screening for **SecureTrust Bank**. CreditWise evaluates applicant financial, demographic, and credit bureau attributes to predict loan approvals accurately, transparently, and without human bias.

---

## 📌 Business Problem
Manual loan verification is slow, subjective, and inconsistent, leading to two costly outcomes:
1. **False Negatives (Lost Business):** Creditworthy applicants get rejected due to rigid or inconsistent manual checks.
2. **False Positives (Financial Loss):** High-risk borrowers get approved, increasing default rates.

**Objective:** Build an automated, explainable ML pipeline that screens incoming loan applications before final human sign-off.

---

## 📊 Dataset Overview
Each record represents a loan applicant across urban, semi-urban, and rural regions with **19 predictive features** and 1 binary target (`Loan_Approved`):

* **Financials & Liabilities:** `Applicant_Income`, `Coapplicant_Income`, `Savings`, `Collateral_Value`, `DTI_Ratio`, `Existing_Loans`
* **Credit & Loan Terms:** `Credit_Score`, `Loan_Amount`, `Loan_Term`, `Loan_Purpose`
* **Applicant Profile:** `Employment_Status`, `Employer_Category`, `Education_Level`, `Age`, `Marital_Status`, `Dependents`, `Property_Area`, `Gender`

---

## ⚙️ Technical Approach & Pipeline
1. **Exploratory Data Analysis (EDA):** Analyzed approval distributions across credit scores, Debt-to-Income (DTI) ratios, and property areas to identify key risk thresholds.
2. **Preprocessing & Feature Engineering:**
   * Handled missing values and outliers across income and collateral fields.
   * Created composite financial ratios (e.g., Total Household Income, Loan-to-Collateral Ratio).
   * Encoded categorical variables and scaled numerical features.
3. **Model Training & Evaluation:** Trained and compared **Logistic Regression, Random Forest, and XGBoost**, tuning classification thresholds to balance **Precision** (minimizing defaults) and **Recall** (retaining good customers).
4. **Explainability & Fairness Auditing:**
   * Integrated **SHAP / Feature Importance** so loan officers can inspect the exact reasons behind every prediction.
   * Audited model outputs across `Gender` and `Property_Area` to verify unbiased decision-making.

---

## 📈 Key Results *(Update with your numbers)*
| Metric | Score | Business Interpretation |
| :--- | :--- | :--- |
| **ROC-AUC** | `0.XX` | Strong separation between creditworthy and high-risk applicants |
| **Precision** | `XX%` | Minimizes approving high-risk loans (reduces default exposure) |
| **Recall** | `XX%` | Captures eligible borrowers (reduces lost business) |
| **F1-Score** | `0.XX` | Balanced trade-off between risk and growth |

**Top Risk Drivers:** `Credit_Score`, `DTI_Ratio`, `Total_Income`, and `Collateral_Value`.

---

## 🛠️ Tech Stack
* **Language:** Python 3.x
* **Data & ML:** Pandas, NumPy, Scikit-learn, XGBoost, SHAP
* **Visualization:** Matplotlib, Seaborn
* **Deployment *(if applicable)*:** Streamlit / FastAPI

---

## 🚀 How to Run Locally

```bash
# 1. Clone the repository
git clone [https://github.com/](https://github.com/)<your-username>/creditwise-loan-system.git
cd creditwise-loan-system

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the notebook or web app
streamlit run app.py
