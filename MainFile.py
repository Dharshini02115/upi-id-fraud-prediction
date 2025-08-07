import pandas as pd
from sklearn.preprocessing import OrdinalEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib

print("Step 1: Data Loading")
df = pd.read_csv('archive/upi_fraud_dataset.csv')
print(df.head())

print("\nStep 2: Data Preprocessing")
df = df.dropna()

encoder = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)
categorical_cols = ['upi_number', 'category', 'state']
df[categorical_cols] = encoder.fit_transform(df[categorical_cols])

# Save encoder
joblib.dump(encoder, 'encoder.pkl')

print("\nEncoded Data Sample:\n", df.head())

X = df.drop('fraud_risk', axis=1)
y = df['fraud_risk']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("\nTraining Random Forest...")
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
joblib.dump(rf, 'rf_model.pkl')  # Save model

y_pred_rf = rf.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred_rf) * 100)
print("Classification Report:\n", classification_report(y_test, y_pred_rf))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred_rf))

print("\nStep 6: Predict on New Input")
trans_hour = int(input("Hour (0-23): "))
trans_day = int(input("Day (1-31): "))
trans_month = int(input("Month (1-12): "))
trans_year = int(input("Year (e.g., 2025): "))
category = input("Category: ")
upi_number = input("UPI Number: ")
age = int(input("Age: "))
amount = float(input("Transaction Amount: "))
state = input("State: ")
zip_code = int(input("ZIP: "))

input_dict = {
    'trans_hour': trans_hour,
    'trans_day': trans_day,
    'trans_month': trans_month,
    'trans_year': trans_year,
    'category': category,
    'upi_number': upi_number,
    'age': age,
    'trans_amount': amount,
    'state': state,
    'zip': zip_code
}
input_df = pd.DataFrame([input_dict])
input_df[categorical_cols] = encoder.transform(input_df[categorical_cols])
input_df = input_df[X.columns]

pred = rf.predict(input_df)[0]
print(f"\nPrediction (fraud_risk): {pred}")