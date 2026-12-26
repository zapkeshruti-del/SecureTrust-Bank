
from flask import Flask, render_template, request
import joblib
import pandas as pd

app = Flask(__name__)

# Load saved model and preprocessor
saved_data = joblib.load('model/loan_model.pkl')

preprocessor = saved_data['preprocessor']
model = saved_data['model']


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():

    try:
        # Get input values from HTML form
        input_data = {
            'Applicant_Income': float(request.form['Applicant_Income']),
            'Coapplicant_Income': float(request.form['Coapplicant_Income']),
            'Dependents': float(request.form['Dependents']),
            'Credit_Score': float(request.form['Credit_Score']),
            'Existing_Loans': float(request.form['Existing_Loans']),
            'DTI_Ratio': float(request.form['DTI_Ratio']),
            'Savings': float(request.form['Savings']),
            'Collateral_Value': float(request.form['Collateral_Value']),
            'Loan_Amount': float(request.form['Loan_Amount']),
            'Loan_Term': float(request.form['Loan_Term']),
            'Employment_Status': request.form['Employment_Status'],
            'Loan_Purpose': request.form['Loan_Purpose'],
            'Employer_Category': request.form['Employer_Category']
        }

        # Convert input into DataFrame
        input_df = pd.DataFrame([input_data])

        # Preprocess input data
        input_scaled = preprocessor.transform(input_df)

        # Predict loan approval
        prediction = model.predict(input_scaled)

        if prediction[0] == 1:
            result = "Congratulations! Your Loan is Approved."
        else:
            result = "Sorry! Your Loan is Rejected."

        return render_template('result.html', prediction=result)

    except (ValueError, KeyError) as e:
        return f"Invalid input: {e}", 400


if __name__ == '__main__':
    app.run(debug=True)
