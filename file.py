# credit_card_fraud_detection.py

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from imblearn.over_sampling import SMOTE
import matplotlib.pyplot as plt
import seaborn as sns

# -----------------------------------------
#  STEP 1: Load or Create Sample Data
# -----------------------------------------
# For demo: Create a small simulated dataset (you can replace this with real data)
np.random.seed(42)
n_samples = 1000
data = pd.DataFrame({
    'TransactionAmount': np.random.normal(100, 50, n_samples),
    'TransactionTime': np.random.randint(0, 24, n_samples),
    'Age': np.random.randint(18, 70, n_samples),
    'IsInternational': np.random.randint(0, 2, n_samples),
    'Fraud': np.random.choice([0, 1], size=n_samples, p=[0.95, 0.05])  # imbalanced
})

print(" First 5 rows of the dataset:\n", data.head())

# -----------------------------------------
#  STEP 2: Prepare Data
# -----------------------------------------
X = data[['TransactionAmount', 'TransactionTime', 'Age', 'IsInternational']]
y = data['Fraud']

# Scale the features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.3, random_state=42, stratify=y
)

# -----------------------------------------
#  STEP 3: Handle Class Imbalance with SMOTE
# -----------------------------------------
smote = SMOTE(random_state=42)
X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

print(f"\n Before SMOTE: {sum(y_train==1)} frauds, {sum(y_train==0)} non-frauds")
print(f" After SMOTE: {sum(y_train_res==1)} frauds, {sum(y_train_res==0)} non-frauds")

# -----------------------------------------
#  STEP 4: Train Random Forest Classifier
# -----------------------------------------
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train_res, y_train_res)

# Predict on test set
y_pred = rf_model.predict(X_test)

# -----------------------------------------
#  STEP 5: Evaluate Model
# -----------------------------------------
print("\n Model Accuracy:", accuracy_score(y_test, y_pred))
print("\n Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\n Classification Report:\n", classification_report(y_test, y_pred))

# Visualize confusion matrix
plt.figure(figsize=(5, 4))
sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt='d', cmap='Blues')
plt.title("Confusion Matrix - Credit Card Fraud Detection")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# -----------------------------------------
#  STEP 6: Predict for a New Transaction
# -----------------------------------------
sample = [[250, 14, 32, 1]]  # Example transaction
sample_scaled = scaler.transform(sample)
prediction = rf_model.predict(sample_scaled)
print("\n Fraud Prediction for sample transaction:", "FRAUD" if prediction[0] == 1 else "SAFE")
