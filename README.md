
# 🏦 SecureTrust Bank - Loan Approval Prediction

## 📌 Project Overview

SecureTrust Bank Loan Approval Prediction is a Machine Learning web application that predicts whether a loan application will be **Approved or Rejected** based on applicant financial and employment details.

The project uses **Logistic Regression** for classification and **Flask** to provide a user-friendly web interface.

## 🎯 Objectives

- Predict loan approval using Machine Learning.
- Analyze applicant financial information.
- Handle missing values and categorical data.
- Evaluate model performance using classification metrics.
- Provide real-time predictions through a Flask web application.

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Logistic Regression
- Flask
- HTML
- CSS
- Joblib
- PyCharm

## 📂 Project Structure

```text
SecureTrust-Bank/
│
├── dataset/
│   └── loan_approval_data.csv
│
├── model/
│   └── loan_model.pkl
│
├── templates/
│   ├── index.html
│   └── result.html
│
├── static/
│   └── style.css
│
├── app.py
├── train_model.py
├── requirements.txt
└── README.md
```

## ⚙️ Machine Learning Workflow

1. Data Collection
2. Data Preprocessing
3. Feature Selection
4. Handling Missing Values
5. Encoding Categorical Features
6. Feature Scaling using StandardScaler
7. Train-Test Split (80:20)
8. Logistic Regression Model Training
9. Model Prediction
10. Model Evaluation
11. Model Saving using Joblib

## 🤖 Machine Learning Algorithm

**Logistic Regression**

Logistic Regression is a supervised Machine Learning algorithm used for binary classification.

In this project, it predicts two classes:

- 1 - Loan Approved
- 0 - Loan Rejected

## 📊 Model Performance

The model was evaluated using a testing dataset of 190 records.

| Evaluation Metric | Result |
|---|---:|
| Accuracy | 87.37% |
| Rejected Precision | 89% |
| Approved Precision | 83% |
| Rejected Recall | 93% |
| Approved Recall | 75% |
| Weighted F1-Score | 87% |

## 🌐 Web Application Features

- User-friendly loan application form.
- Applicant financial details input.
- Employment status selection.
- Loan purpose selection.
- Machine Learning-based prediction.
- Displays Approved or Rejected results.
- Responsive blue-and-white interface.

## 🚀 Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR-USERNAME/SecureTrust-Bank.git
```

### 2. Navigate to Project Folder

```bash
cd SecureTrust-Bank
```

### 3. Create Virtual Environment (Optional)

```bash
python -m venv venv
```

### 4. Activate Virtual Environment

Windows:

```bash
venv\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Flask Application

```bash
python app.py
```

### 7. Open in Browser

```text
http://127.0.0.1:5000/
```

## 📈 Future Enhancements

- Compare multiple Machine Learning algorithms.
- Improve model performance through hyperparameter tuning.
- Add interactive data visualizations.
- Add user authentication.
- Deploy the application online.

## ⚠️ Disclaimer

This project is developed for educational purposes. Predictions are based on the training dataset and should not be used as the sole basis for real-world loan approval decisions.

## 👩‍💻 Author

**Shruti-zapke**

Machine Learning Project

---

⭐ If you find this project useful, consider giving it a star!

