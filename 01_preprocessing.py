import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Set output directory
OUTPUT_DIR = r"C:\Users\khush\OneDrive\Desktop\HIV\HIV Project complete data"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Load dataset
print("Loading dataset...")
data_path = r"C:\Users\khush\OneDrive\Desktop\HIV\HIV Project complete data\HIV_FULL_DATASET.csv"
df = pd.read_csv(data_path)

print(f"Initial shape: {df.shape}")

# 1. Basic Cleaning & Duplicate Handling
print("Handling missing values and duplicates...")
# Drop duplicates based on SMILES, keeping the one with highest pIC50
df = df.sort_values('pIC50', ascending=False).drop_duplicates(subset='smiles', keep='first')
print(f"Shape after duplicate removal: {df.shape}")

# Handle missing values
# For numeric, fill with median. For categorical, fill with 'Unknown'
numeric_cols = df.select_dtypes(include=[np.number]).columns
categorical_cols = df.select_dtypes(exclude=[np.number]).columns

for col in numeric_cols:
    df[col] = df[col].fillna(df[col].median())

for col in categorical_cols:
    df[col] = df[col].fillna("Unknown")

print(f"Shape after missing value handling: {df.shape}")

# 2. EDA Visualizations
print("Generating EDA Visualizations...")
sns.set_theme(style="whitegrid")

# Plot 1: Missing values bar chart (Before imputation)
df_raw = pd.read_csv(data_path)
missing_counts = df_raw.isnull().sum()
missing_counts = missing_counts[missing_counts > 0].sort_values(ascending=False)
plt.figure(figsize=(10, 6))
if len(missing_counts) > 0:
    sns.barplot(x=missing_counts.values, y=missing_counts.index, palette='Reds_r', hue=missing_counts.index, legend=False)
    plt.title('Plot 1: Count of Missing Values per Feature')
    plt.xlabel('Number of Missing Values')
else:
    plt.text(0.5, 0.5, 'No Missing Values', ha='center', va='center', fontsize=15)
    plt.title('Plot 1: Missing Values')
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "01_missing_values_bar.png"))
plt.close()

# Plot 2: Distribution of pIC50
plt.figure(figsize=(8, 5))
sns.histplot(df['pIC50'], bins=30, kde=True, color='purple')
plt.title('Plot 2: Distribution of pIC50 (Activity)')
plt.xlabel('pIC50')
plt.ylabel('Frequency')
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "02_pIC50_distribution.png"))
plt.close()

# Plot 3: Molecular Weight Distribution
if 'mol_weight' in df.columns:
    plt.figure(figsize=(8, 5))
    sns.histplot(df['mol_weight'], bins=30, kde=True, color='blue')
    plt.title('Plot 3: Molecular Weight Distribution')
    plt.xlabel('Molecular Weight (Da)')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "03_molecular_weight_dist.png"))
    plt.close()

# Plot 4: AlogP Distribution
if 'alogp' in df.columns:
    plt.figure(figsize=(8, 5))
    sns.histplot(df['alogp'], bins=30, kde=True, color='green')
    plt.title('Plot 4: LogP (Lipophilicity) Distribution')
    plt.xlabel('AlogP')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "04_logP_distribution.png"))
    plt.close()

# Plot 5: HBA vs HBD Scatter
if 'hba' in df.columns and 'hbd' in df.columns:
    plt.figure(figsize=(8, 5))
    sns.scatterplot(x='hba', y='hbd', data=df, alpha=0.5, color='darkorange')
    plt.title('Plot 5: HBA vs HBD')
    plt.xlabel('Hydrogen Bond Acceptors')
    plt.ylabel('Hydrogen Bond Donors')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "05_HBA_HBD_scatter.png"))
    plt.close()

# Plot 6: Correlation Matrix
plt.figure(figsize=(10, 8))
key_numeric = ['alogp', 'hba', 'hbd', 'psa', 'mol_weight', 'num_ro5_violations', 'pIC50']
avail_key_num = [col for col in key_numeric if col in df.columns]
corr = df[avail_key_num].corr()
sns.heatmap(corr, cmap='coolwarm', annot=True, fmt='.2f', linewidths=0.5)
plt.title('Plot 6: Correlation Matrix of Key Features')
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "06_correlation_matrix.png"))
plt.close()

# Plot 7: Active vs Inactive Pie Chart
if 'is_active' in df.columns:
    plt.figure(figsize=(6, 6))
    counts = df['is_active'].value_counts()
    plt.pie(counts, labels=['Active', 'Inactive'] if len(counts)==2 else counts.index, autopct='%1.1f%%', colors=['lightgreen', 'lightcoral'])
    plt.title('Plot 7: Active vs Inactive Compounds')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "07_active_vs_inactive_pie.png"))
    plt.close()

# Plot 8: RO5 Violations Bar Chart
if 'num_ro5_violations' in df.columns:
    plt.figure(figsize=(8, 5))
    sns.countplot(x='num_ro5_violations', data=df, palette='viridis')
    plt.title('Plot 8: Rule of 5 Violations Distribution')
    plt.xlabel('Number of Violations')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "08_ro5_violations_bar.png"))
    plt.close()

# Plot 9: pIC50 vs Molecular Weight
if 'mol_weight' in df.columns:
    plt.figure(figsize=(8, 5))
    sns.scatterplot(x='mol_weight', y='pIC50', data=df, alpha=0.5, color='teal')
    plt.title('Plot 9: pIC50 vs Molecular Weight')
    plt.xlabel('Molecular Weight')
    plt.ylabel('pIC50')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "09_pIC50_vs_MolWeight.png"))
    plt.close()

# Plot 10: pIC50 Boxplot by RO5 Violations
if 'num_ro5_violations' in df.columns:
    plt.figure(figsize=(8, 5))
    sns.boxplot(x='num_ro5_violations', y='pIC50', data=df, palette='Set2')
    plt.title('Plot 10: pIC50 vs RO5 Violations')
    plt.xlabel('Number of RO5 Violations')
    plt.ylabel('pIC50')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "10_pIC50_by_RO5.png"))
    plt.close()


# Plot 11: Dataset Count Changes
plt.figure(figsize=(8, 5))
original_count = len(df_raw)
duplicate_count = len(df_raw) - len(df)
final_count = len(df)
counts_df = pd.DataFrame({
    'Stage': ['Original Dataset', 'Removed Duplicates', 'Final Preprocessed'],
    'Count': [original_count, duplicate_count, final_count]
})
sns.barplot(x='Stage', y='Count', data=counts_df, palette='Blues_d', hue='Stage', legend=False)
plt.title('Plot 11: Dataset Size Progression')
plt.ylabel('Number of Compounds')
for index, row in counts_df.iterrows():
    plt.text(index, row.Count, f'{row.Count}', color='black', ha="center", va="bottom")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "11_dataset_count_changes.png"))
plt.close()

# 3. Export Datasets
print("Exporting Datasets...")

# ML READY DATASET: compound id, name, features, target (pIC50)
ml_features = ['compound_id', 'compound_name', 'alogp', 'hba', 'hbd', 'psa', 'mol_weight', 'num_ro5_violations', 'pIC50']
# Use available features if some are missing
available_ml_features = [f for f in ml_features if f in df.columns]
ml_df = df[available_ml_features]
ml_out = os.path.join(OUTPUT_DIR, "ML_READY_DATASET.csv")
ml_df.to_csv(ml_out, index=False)
print(f"Saved ML ready dataset to: {ml_out}")

# SMILES READY DATASET: compound id, name, smiles
smiles_features = ['compound_id', 'compound_name', 'smiles']
available_smiles_features = [f for f in smiles_features if f in df.columns]
smiles_df = df[available_smiles_features]
smiles_out = os.path.join(OUTPUT_DIR, "SMILES_READY_DATASET.csv")
smiles_df.to_csv(smiles_out, index=False)
print(f"Saved SMILES ready dataset to: {smiles_out}")

print("Preprocessing complete!")
