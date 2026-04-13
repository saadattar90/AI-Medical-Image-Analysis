import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib

# Load dataset
file_path = "data/predictive_maintenance.csv"
data = pd.read_csv(file_path)

# Select columns
data = data[['Air temperature [K]', 'Process temperature [K]', 
             'Rotational speed [rpm]', 'Torque [Nm]', 
             'Tool wear [min]', 'Target']]

# Rename columns
data.columns = ['temp_air', 'temp_process', 'speed', 'torque', 'wear', 'failure']

# Drop missing values
data = data.dropna()

# Features and target
X = data[['temp_air', 'temp_process', 'speed', 'torque', 'wear']]
y = data['failure']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Train model
model = RandomForestClassifier(n_estimators=100)
model.fit(X_train, y_train)

# Predict
predictions = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, predictions)
print("Model Accuracy:", accuracy)

# Save model
joblib.dump(model, "models/predictive_model.pkl")
print("Model saved successfully!")

# Sample prediction
sample = [[300, 310, 1500, 40, 200]]
prediction = model.predict(sample)

if prediction[0] == 1:
    print("⚠️ Machine Failure Predicted!")
else:
    print("✅ Machine Running Normally")