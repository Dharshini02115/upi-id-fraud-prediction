# Load model and encoder
import streamlit as st
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import OrdinalEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

st.title("🔍 UPI Fraud Detection System")

# Load dataset
df = pd.read_csv('archive/upi_fraud_dataset.csv')
df = df.dropna()
st.header("Data Preview")
st.write(df.head())

# Encode
categorical_cols = ['upi_number', 'category', 'state']
encoder = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)
df[categorical_cols] = encoder.fit_transform(df[categorical_cols])

# Save encoder
joblib.dump(encoder, 'encoder.pkl')

X = df.drop('fraud_risk', axis=1)
y = df['fraud_risk']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
joblib.dump(model, 'rf_model.pkl')

y_pred = model.predict(X_test)
st.subheader("Model Performance")
st.write("Accuracy:", accuracy_score(y_test, y_pred) * 100)
st.text("Classification Report:\n" + classification_report(y_test, y_pred))

# Prediction
st.header("🔮 Predict Fraud Risk")

with st.form("fraud_form"):
    trans_hour = st.number_input("Hour", 0, 23)
    trans_day = st.number_input("Day", 1, 31)
    trans_month = st.number_input("Month", 1, 12)
    trans_year = st.number_input("Year", 2000, 2100, value=2025)
    category = st.text_input("Category")
    upi_number = st.text_input("UPI Number")
    age = st.number_input("Age", 1, 120)
    trans_amount = st.number_input("Amount", 0.0)
    state = st.text_input("State")
    zip_code = st.number_input("ZIP", 100000, 999999)

    submit = st.form_submit_button("Predict")

if submit:
    input_dict = {
        'trans_hour': trans_hour,
        'trans_day': trans_day,
        'trans_month': trans_month,
        'trans_year': trans_year,
        'category': category,
        'upi_number': upi_number,
        'age': age,
        'trans_amount': trans_amount,
        'state': state,
        'zip': zip_code
    }

    input_df = pd.DataFrame([input_dict])
    encoder = joblib.load('encoder.pkl')
    model = joblib.load('rf_model.pkl')
    input_df[categorical_cols] = encoder.transform(input_df[categorical_cols])
    input_df = input_df[X.columns]

    prediction = model.predict(input_df)[0]
    st.success(f"Prediction (fraud_risk): {prediction}")
    model = joblib.load("rf_model.pkl")
encoder = joblib.load("encoder.pkl")

st.title("🔍 UPI Fraud Detection System")

# Input form
time = st.slider("Transaction Hour (0-23)", 0, 23, 12)
amount = st.number_input("Transaction Amount", min_value=1)
state = st.text_input("State")
category = st.text_input("Transaction Category")
age = st.number_input("User Age", min_value=1)

if st.button("Predict"):
    input_df = pd.DataFrame([[time, amount, state, category, age]],
                            columns=['Time', 'Amount', 'State', 'Category', 'Age'])
    input_df[['State', 'Category']] = encoder.transform(input_df[['State', 'Category']])

    prediction = model.predict(input_df)[0]
    if prediction == 1:
        st.error("⚠️ Fraudulent Transaction Detected!")
    else:
        st.success("✅ Transaction is Safe.")