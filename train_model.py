import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report





df = pd.read_csv("Datasets/loan_approval_data.csv")

# Remove rows where target is missing
df = df.dropna(subset=['Loan_Approved'])

# Feature Selection
selected_features = [
    'Applicant_Income',
    'Coapplicant_Income',
    'Dependents',
    'Credit_Score',
    'Existing_Loans',
    'DTI_Ratio',
    'Savings',
    'Collateral_Value',
    'Loan_Amount',
    'Loan_Term',
    'Employment_Status',
    'Loan_Purpose',
    'Employer_Category'
]

# Independent Variables
X = df[selected_features]

# Dependent Variable
y = df['Loan_Approved'].map({
    'Yes': 1,
    'No': 0
})



# Splitting the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
numerical_features = [
    'Applicant_Income',
    'Coapplicant_Income',
    'Dependents',
    'Credit_Score',
    'Existing_Loans',
    'DTI_Ratio',
    'Savings',
    'Collateral_Value',
    'Loan_Amount',
    'Loan_Term'
]

categorical_features = [
    'Employment_Status',
    'Loan_Purpose',
    'Employer_Category'
]
# Numerical preprocessing
numerical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

# Categorical preprocessing
categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(handle_unknown='ignore'))
])
preprocessor = ColumnTransformer(transformers=[
    ('num', numerical_transformer, numerical_features),
    ('cat', categorical_transformer, categorical_features)
])
X_train_scaled = preprocessor.fit_transform(X_train)

X_test_scaled = preprocessor.transform(X_test)


model = LogisticRegression(random_state=42, max_iter=1000)

# Train the model
model.fit(X_train_scaled, y_train)
y_pred = model.predict(X_test_scaled)

print("First 10 Predictions:")
print(y_pred[:10])

# Calculate model accuracy
accuracy = accuracy_score(y_test, y_pred)

print("Model Accuracy:", accuracy * 100, "%")
# Generate confusion matrix
cm = confusion_matrix(y_test, y_pred)

print("Confusion Matrix:")
print(cm)
print("Classification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=["Rejected", "Approved"]
))
import joblib

# Save preprocessor and trained model
joblib.dump(
    {
        'preprocessor': preprocessor,
        'model': model
    },
    'Model/loan_model.pkl'
)

print("Model Saved Successfully!")

