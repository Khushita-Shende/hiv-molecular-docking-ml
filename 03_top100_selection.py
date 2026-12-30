import pandas as pd
import numpy as np
import os
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

# Paths
INPUT_PATH = r"C:\Users\khush\OneDrive\Desktop\HIV\HIV Project complete data\ML_READY_DATASET.csv"
SMILES_PATH = r"C:\Users\khush\OneDrive\Desktop\HIV\HIV Project complete data\SMILES_READY_DATASET.csv"
OUTPUT_DIR = r"C:\Users\khush\OneDrive\Desktop\HIV\HIV Project complete data"

# Load data
print("Loading datasets...")
df = pd.read_csv(INPUT_PATH)
df_smiles = pd.read_csv(SMILES_PATH)

# Features used for ML
features = ['alogp', 'hba', 'hbd', 'psa', 'mol_weight', 'num_ro5_violations']
X = df[features].values
y = df['pIC50'].values

# 1. Re-train the Best Model (Random Forest Regressor)
print("Training the best model (Random Forest) for ranking...")
# Using a Regressor to get specific pIC50 values for ranking
rf = RandomForestRegressor(n_estimators=200, max_depth=20, random_state=42)
rf.fit(X, y) # Training on full data to get best possible predictions for ranking

# 2. Predict for all 33,473 compounds
print("Predicting scores for all 33,473 compounds...")
predicted_pIC50 = rf.predict(X)

# 3. Create Full Dataset with Predictions
full_results = df_smiles.copy()
full_results['Experimental_pIC50'] = df['pIC50']
full_results['ML_Predicted_pIC50'] = predicted_pIC50

# Save full dataset predictions
full_out_path = os.path.join(OUTPUT_DIR, "ML_PREDICTIONS_FULL_DATASET.csv")
full_results.to_csv(full_out_path, index=False)
print(f"Saved full predictions to: {full_out_path}")

# 4. Extract and Save Top 100
print("Selecting top 100 compounds...")
top100 = full_results.sort_values(by='ML_Predicted_pIC50', ascending=False).head(100)

top100_out_path = os.path.join(OUTPUT_DIR, "TOP100_ML_PREDICTIONS.csv")
top100.to_csv(top100_out_path, index=False)
print(f"Saved Top 100 compounds to: {top100_out_path}")

print("Phase 3 complete!")
