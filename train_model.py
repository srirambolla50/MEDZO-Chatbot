# train_model.py
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import pickle
import warnings

# Ignore warnings for a cleaner output
warnings.filterwarnings("ignore")

print("Script started: Training the Ensemble Learning model...")

# --- Data Loading ---
try:
    training_data = pd.read_csv('Training.csv')
    testing_data = pd.read_csv('Testing.csv')
except FileNotFoundError:
    print("Error: Make sure 'Training.csv' and 'Testing.csv' are in the project folder.")
    exit()

# --- Data Preparation ---
# Combine both files to create a larger, more robust dataset
combined_data = pd.concat([training_data, testing_data], ignore_index=True)

# Clean up any unnecessary columns
if 'Unnamed: 133' in combined_data.columns:
    combined_data = combined_data.drop('Unnamed: 133', axis=1)

# Separate the features (symptoms) from the target (disease)
X = combined_data.drop('prognosis', axis=1)
y = combined_data['prognosis']

# Split the data for training and final validation
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# --- Model Training ---
# We are using RandomForestClassifier, a powerful Ensemble Learning model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
print("Model training complete.")

# --- Model Evaluation ---
# Test the model on data it has never seen before
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)
print(f"\n--- Model Evaluation Report ---")
print(f"Final Model Accuracy: {accuracy * 100:.2f}%")

# --- Saving the Final Model and Symptoms List ---
with open('disease_model.pkl', 'wb') as file:
    pickle.dump(model, file)
print("\nEnsemble model saved as 'disease_model.pkl'")

symptoms = X.columns.tolist()
with open('symptoms.pkl', 'wb') as file:
    pickle.dump(symptoms, file)
print("Symptoms list saved as 'symptoms.pkl'")