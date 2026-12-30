import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, confusion_matrix)
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier
import torch
import torch.nn as nn
import torch.optim as optim

# Set visual style
sns.set_theme(style="white")

# Paths
INPUT_PATH = r"C:\Users\khush\OneDrive\Desktop\HIV\HIV Project complete data\ML_READY_DATASET.csv"
OUTPUT_DIR = r"C:\Users\khush\OneDrive\Desktop\HIV\HIV Project complete data"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Load data
print("Loading preprocessed dataset...")
df = pd.read_csv(INPUT_PATH)
features = ['alogp', 'hba', 'hbd', 'psa', 'mol_weight', 'num_ro5_violations']
X = df[features].values
y = df['pIC50'].values

# Define Classification Target (Threshold pIC50 >= 6.0 as Active)
y_class = (y >= 6.0).astype(int)

# Split data for training
X_train, X_test, y_train_c, y_test_c = train_test_split(
    X, y_class, test_size=0.2, random_state=42
)

# Scale data
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
X_full_scaled = scaler.transform(X) # For full dataset prediction

results_clf = []

def save_classification_visual(y_true_full, y_pred_full, model_name, filename_prefix):
    # Calculate Metrics on the FULL dataset as requested
    acc = accuracy_score(y_true_full, y_pred_full)
    prec = precision_score(y_true_full, y_pred_full)
    rec = recall_score(y_true_full, y_pred_full)
    f1 = f1_score(y_true_full, y_pred_full)
    
    # Create Dual Plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # Left: Confusion Matrix (Full Dataset)
    cm = confusion_matrix(y_true_full, y_pred_full)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax1, 
                xticklabels=['Inactive', 'Active'], yticklabels=['Inactive', 'Active'])
    ax1.set_title(f'Confusion Matrix - {model_name} (Full Dataset: {len(y_true_full)})')
    ax1.set_xlabel('Predicted')
    ax1.set_ylabel('True')
    
    # Right: Performance Metrics Bar Chart
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1']
    scores = [acc, prec, rec, f1]
    colors = ['skyblue', 'lightgreen', 'salmon', 'gold']
    bars = ax2.bar(metrics, scores, color=colors, edgecolor='black')
    ax2.set_ylim(0, 1.1)
    ax2.set_title(f'Performance Metrics - {model_name}')
    ax2.set_ylabel('Score')
    ax2.grid(axis='y', linestyle='--', alpha=0.7)
    
    # Add labels on bars
    for bar in bars:
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                f'{height:.3f}', ha='center', va='bottom', fontweight='bold')
    
    plt.suptitle(f'Fig: {model_name} Classification Analysis', fontsize=16, y=0.05)
    plt.tight_layout(rect=[0, 0.05, 1, 0.95])
    plt.savefig(os.path.join(OUTPUT_DIR, f'{filename_prefix}_classification.png'))
    plt.close()
    
    return {'Model': model_name, 'Accuracy': acc, 'Precision': prec, 'Recall': rec, 'F1': f1}

# 1. Random Forest
print("1/9: Training Random Forest...")
rf = RandomForestClassifier(n_estimators=200, random_state=42)
rf.fit(X_train, y_train_c)
y_pred_full = rf.predict(X)
results_clf.append(save_classification_visual(y_class, y_pred_full, 'Random Forest', '24_rf'))

# 2. Decision Tree
print("2/9: Training Decision Tree...")
dt = DecisionTreeClassifier(random_state=42)
dt.fit(X_train, y_train_c)
y_pred_full = dt.predict(X)
results_clf.append(save_classification_visual(y_class, y_pred_full, 'Decision Tree', '25_dt'))

# 3. XGBoost
print("3/9: Training XGBoost...")
xg = xgb.XGBClassifier(n_estimators=200, random_state=42)
xg.fit(X_train, y_train_c)
y_pred_full = xg.predict(X)
results_clf.append(save_classification_visual(y_class, y_pred_full, 'XGBoost', '26_xgboost'))

# 4. LightGBM
print("4/9: Training LightGBM...")
lgb_c = lgb.LGBMClassifier(n_estimators=200, random_state=42, verbose=-1)
lgb_c.fit(X_train, y_train_c)
y_pred_full = lgb_c.predict(X)
results_clf.append(save_classification_visual(y_class, y_pred_full, 'LightGBM', '27_lightgbm'))

# 5. CatBoost
print("5/9: Training CatBoost...")
cb = CatBoostClassifier(iterations=500, verbose=0, random_state=42)
cb.fit(X_train, y_train_c)
y_pred_full = cb.predict(X)
results_clf.append(save_classification_visual(y_class, y_pred_full, 'CatBoost', '28_catboost'))

# 6. KNN
print("6/9: Training KNN...")
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train_scaled, y_train_c)
y_pred_full = knn.predict(X_full_scaled)
results_clf.append(save_classification_visual(y_class, y_pred_full, 'KNN', '29_knn'))

# 7. Gradient Boosting
print("7/9: Training Gradient Boosting...")
gb = GradientBoostingClassifier(n_estimators=200, random_state=42)
gb.fit(X_train, y_train_c)
y_pred_full = gb.predict(X)
results_clf.append(save_classification_visual(y_class, y_pred_full, 'Gradient Boosting', '30_gb'))

# PyTorch Tensors
X_train_t = torch.FloatTensor(X_train_scaled)
y_train_ct = torch.FloatTensor(y_train_c).view(-1, 1)
X_full_t = torch.FloatTensor(X_full_scaled)
X_full_cnn_t = X_full_t.unsqueeze(1)

# 8. Deep Learning (MLP)
print("8/9: Training Deep Learning (MLP)...")
class MLP_C(nn.Module):
    def __init__(self, input_dim):
        super(MLP_C, self).__init__()
        self.net = nn.Sequential(nn.Linear(input_dim, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1), nn.Sigmoid())
    def forward(self, x): return self.net(x)
mlp = MLP_C(X_train.shape[1])
opt = optim.Adam(mlp.parameters(), lr=0.001)
crit = nn.BCELoss()
for _ in range(100):
    opt.zero_grad(); loss = crit(mlp(X_train_t), y_train_ct); loss.backward(); opt.step()
mlp.eval()
with torch.no_grad(): y_pred_full = (mlp(X_full_t).numpy().flatten() > 0.5).astype(int)
results_clf.append(save_classification_visual(y_class, y_pred_full, 'Deep Learning (MLP)', '31_mlp'))

# 9. CNN (1D)
print("9/9: Training CNN (1D)...")
class CNN1D_C(nn.Module):
    def __init__(self, input_dim):
        super(CNN1D_C, self).__init__()
        self.conv = nn.Sequential(nn.Conv1d(1, 64, 2), nn.ReLU(), nn.Flatten())
        self.fc = nn.Sequential(nn.Linear(64*(input_dim-1), 64), nn.ReLU(), nn.Linear(64, 1), nn.Sigmoid())
    def forward(self, x): 
        x = self.conv(x)
        return self.fc(x)
cnn = CNN1D_C(X_train.shape[1])
opt_c = optim.Adam(cnn.parameters(), lr=0.001)
X_train_cnn_t = X_train_t.unsqueeze(1)
for _ in range(100):
    opt_c.zero_grad(); loss = crit(cnn(X_train_cnn_t), y_train_ct); loss.backward(); opt_c.step()
cnn.eval()
with torch.no_grad(): y_pred_full = (cnn(X_full_cnn_t).numpy().flatten() > 0.5).astype(int)
results_clf.append(save_classification_visual(y_class, y_pred_full, 'CNN (1D)', '32_cnn'))

# Summary plots
res_c_df = pd.DataFrame(results_clf).sort_values(by='Accuracy', ascending=False)
res_c_df.to_csv(os.path.join(OUTPUT_DIR, 'ML_Classification_Comparison.csv'), index=False)

plt.figure(figsize=(12, 6))
ax = sns.barplot(x='Model', y='Accuracy', data=res_c_df, palette='viridis', hue='Model', legend=False)
plt.xticks(rotation=45)
plt.title('Overall Model Comparison: Classification Accuracy (%)')
plt.ylabel('Accuracy Score')
for p in ax.patches:
    ax.annotate(f'{p.get_height()*100:.2f}%', (p.get_x() + p.get_width() / 2., p.get_height()), ha='center', va='bottom', fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, '23_model_accuracy_classification.png'))
plt.close()

print(f"Phase 2 complete! All results saved in: {OUTPUT_DIR}")
