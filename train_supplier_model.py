import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier
from sklearn.metrics import classification_report

# Load dataset
df = pd.read_csv("inventory_data_without_supplier_performance.csv")

# Drop rows with missing values in required columns
df = df.dropna(subset=['LeadTime', 'DefectRate', 'OnTimeRate'])

# Keep rows within HTML input form's expected ranges
df = df[(df['OnTimeRate'] >= 0.7) & (df['OnTimeRate'] <= 0.9)]
df = df[(df['DefectRate'] >= 0.01) & (df['DefectRate'] <= 0.09)]
df = df[(df['LeadTime'] >= 1) & (df['LeadTime'] <= 14)]

# Define supplier performance classification logic
def classify_performance(row):
    if row['OnTimeRate'] >= 0.85 and row['DefectRate'] <= 0.02 and row['LeadTime'] <= 5:
        return "Good"
    elif row['OnTimeRate'] >= 0.75 and row['DefectRate'] <= 0.05 and row['LeadTime'] <= 7:
        return "Average"
    else:
        return "Poor"

df['SupplierPerformance'] = df.apply(classify_performance, axis=1)

# Show class distribution
print("\nClass distribution:")
print(df['SupplierPerformance'].value_counts())

# Encode labels
label_encoder = LabelEncoder()
df['SupplierPerformance'] = label_encoder.fit_transform(df['SupplierPerformance'])  # Good=1, Average=0, Poor=2 (or similar)

# Feature and target separation
X = df[['OnTimeRate', 'DefectRate', 'LeadTime']]
y = df['SupplierPerformance']

# Ensure we have more than one class to train
if len(set(y)) < 2:
    raise ValueError("Insufficient class variety to train the model.")

# Split into training and testing data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model using XGBoost
model = XGBClassifier(n_estimators=100, max_depth=3, eval_metric='mlogloss')
model.fit(X_train, y_train)

# Evaluate performance
y_pred = model.predict(X_test)
print("\n📊 Classification Report:")
print(classification_report(y_test, y_pred, target_names=label_encoder.classes_))

# Save the model and label encoder
joblib.dump(model, "supplier_model.pkl")
joblib.dump(label_encoder, "supplier_encoder.pkl")
print("\n✅ Model and encoder saved successfully.")
