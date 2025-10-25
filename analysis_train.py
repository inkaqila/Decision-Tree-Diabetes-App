import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, roc_auc_score
import joblib

# --- Config paths ---
DATA_PATH = "diabetes_012_health_indicators.csv"
RESULT_DIR = "hasil_plot"
MODEL_DIR = "models"
os.makedirs(RESULT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

# --- 1. Load dataset ---
df = pd.read_csv(DATA_PATH)
print("Shape:", df.shape)
print(df.head())

# --- 2. Quick info & missing values ---
print("\nData info:")
print(df.info())
print("\nMissing values per column:")
print(df.isnull().sum())

# --- 3. Convert to binary target ---
# Original column: 'Diabetes_012' (0=no, 1=prediabetes, 2=diabetes)
# For binary classification: 0 -> 0 (Tidak), 1 or 2 -> 1 (Ya)
df['DiabetesBinary'] = df['Diabetes_012'].apply(lambda x: 1 if x >= 1 else 0)
df.drop(columns=['Diabetes_012'], inplace=True)

# --- 4. EDA: distribution target ---
plt.figure(figsize=(6,4))
sns.countplot(x='DiabetesBinary', data=df)
plt.title('Distribusi Kelas Target (0=Tidak Diabetes, 1=Pre/Diabetes)')
plt.xlabel('DiabetesBinary')
plt.ylabel('Jumlah')
plt.tight_layout()
plt.savefig(f"{RESULT_DIR}/countplot_target.png")
plt.close()

# --- 5. EDA: correlation heatmap (features vs target) ---
plt.figure(figsize=(10,8))
corr = df.corr()
sns.heatmap(corr, annot=False, cmap='coolwarm', center=0)
plt.title("Correlation Matrix")
plt.tight_layout()
plt.savefig(f"{RESULT_DIR}/correlation_heatmap.png")
plt.close()

# --- 6. Prepare features and target ---
X = df.drop(columns=['DiabetesBinary'])
y = df['DiabetesBinary']

# Optional: list of features
print("\nFeatures:")
print(X.columns.tolist())

# --- 7. Train-test split ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)
print("\nTrain shape:", X_train.shape, "Test shape:", X_test.shape)

# --- 8. Model A: Overfit (no constraints) ---
model_A = DecisionTreeClassifier(random_state=42)  # max_depth=None default
model_A.fit(X_train, y_train)
y_pred_A = model_A.predict(X_test)
y_proba_A = model_A.predict_proba(X_test)[:,1]

# --- 9. Model B: Pruned (limit complexity) ---
model_B = DecisionTreeClassifier(max_depth=4, min_samples_leaf=10, random_state=42)
model_B.fit(X_train, y_train)
y_pred_B = model_B.predict(X_test)
y_proba_B = model_B.predict_proba(X_test)[:,1]

# --- 10. Evaluation function ---
def evaluate_and_save(model_name, y_true, y_pred, y_proba, save_prefix):
    print(f"\n=== Evaluation: {model_name} ===")
    print("Classification Report:")
    print(classification_report(y_true, y_pred))
    cm = confusion_matrix(y_true, y_pred)
    print("Confusion Matrix:\n", cm)
    # Save confusion matrix heatmap
    plt.figure(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Pred 0','Pred 1'], yticklabels=['True 0','True 1'])
    plt.title(f'Confusion Matrix - {model_name}')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.tight_layout()
    plt.savefig(f"{RESULT_DIR}/{save_prefix}_confusion_matrix.png")
    plt.close()

    # ROC
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    auc = roc_auc_score(y_true, y_proba)
    print(f"AUC: {auc:.4f}")
    return fpr, tpr, auc

fpr_A, tpr_A, auc_A = evaluate_and_save("Model_A_Overfit", y_test, y_pred_A, y_proba_A, "A")
fpr_B, tpr_B, auc_B = evaluate_and_save("Model_B_Pruned", y_test, y_pred_B, y_proba_B, "B")

# --- 11. ROC plot overlay A vs B ---
plt.figure(figsize=(8,6))
plt.plot(fpr_A, tpr_A, label=f'Model A (Overfit) AUC = {auc_A:.3f}')
plt.plot(fpr_B, tpr_B, label=f'Model B (Pruned) AUC = {auc_B:.3f}')
plt.plot([0,1],[0,1], linestyle='--', color='grey')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve - Model A vs Model B')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(f"{RESULT_DIR}/roc_curve_A_B.png")
plt.close()

# --- 12. Feature importance (use Model B for interpretability) ---
importances = model_B.feature_importances_
feat_imp_df = pd.DataFrame({'feature': X_train.columns, 'importance': importances})
feat_imp_df = feat_imp_df.sort_values(by='importance', ascending=False)
plt.figure(figsize=(10,6))
sns.barplot(x='importance', y='feature', data=feat_imp_df)
plt.title('Feature Importance (Model B)')
plt.tight_layout()
plt.savefig(f"{RESULT_DIR}/feature_importance.png")
plt.close()

print("\nTop features (Model B):")
print(feat_imp_df.head(10))

# --- 13. Visualize Decision Tree (Model B) ---
plt.figure(figsize=(20,10))
plot_tree(model_B, feature_names=X.columns, class_names=['No','Yes'], filled=True, rounded=True, fontsize=10)
plt.title('Decision Tree - Model B (Pruned)')
plt.tight_layout()
plt.savefig(f"{RESULT_DIR}/tree_modelB.png")
plt.close()

# --- 14. Extract human-readable rules (Model B) ---
r = export_text(model_B, feature_names=list(X.columns))
with open(f"{RESULT_DIR}/rules_modelB.txt", "w") as f:
    f.write(r)
print("\nSaved human-readable rules to:", f"{RESULT_DIR}/rules_modelB.txt")
print("\nSample rules (first 40 lines):")
print("\n".join(r.splitlines()[:40]))

# --- 15. Save models with joblib ---
joblib.dump(model_A, f"{MODEL_DIR}/model_A_overfit.joblib")
joblib.dump(model_B, f"{MODEL_DIR}/model_B_pruned.joblib")
print("\nModels saved to", MODEL_DIR)

# --- 16. Save a simple CSV of test results for reference (optional) ---
test_results = X_test.copy()
test_results['y_true'] = y_test.values
test_results['pred_A'] = y_pred_A
test_results['pred_B'] = y_pred_B
test_results['proba_B'] = y_proba_B
test_results.to_csv(f"{RESULT_DIR}/test_results.csv", index=False)

print("\nAll done. Plots and models saved in hasil_plot/ and models/ respectively.")
