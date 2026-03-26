# ============================================================
#   Student Attendance Risk Predictor
#   Model Training Script
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, ConfusionMatrixDisplay
)

import warnings
warnings.filterwarnings('ignore')

# ── 1. LOAD DATA ───────────────────────────────────────────────
print("=" * 55)
print("  STUDENT ATTENDANCE RISK PREDICTOR")
print("=" * 55)

df = pd.read_csv('/mnt/user-data/outputs/attendance_data.csv')

print(f"\n✅ Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")
print(f"\nFirst 5 rows:\n{df.head()}")
print(f"\nMissing values:\n{df.isnull().sum()}")
print(f"\nClass distribution:\n{df['at_risk'].value_counts()}")
print(f"  0 = Safe  | 1 = At Risk")

# ── 2. PREPROCESSING ───────────────────────────────────────────
print("\n--- Preprocessing ---")

# Encode 'subject' column (text → numbers)
le = LabelEncoder()
df['subject_encoded'] = le.fit_transform(df['subject'])
print(f"Subjects encoded: {dict(zip(le.classes_, le.transform(le.classes_)))}")

# Select features and target
FEATURES = [
    'classes_attended',   # main predictor
    'total_classes',      # context: how many classes held
    'month',              # semester month
    'day_of_week',        # bunking pattern
    'after_holiday',      # holiday effect
    'subject_encoded'     # subject-wise behavior
]
TARGET = 'at_risk'

X = df[FEATURES]
y = df[TARGET]

# Train-Test Split (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\nTrain size : {X_train.shape[0]} samples")
print(f"Test size  : {X_test.shape[0]} samples")

# Feature Scaling (important for Logistic Regression)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

# ── 3. TRAIN MODELS ────────────────────────────────────────────
print("\n--- Training Models ---")

# Model 1: Logistic Regression
lr_model = LogisticRegression(random_state=42)
lr_model.fit(X_train_scaled, y_train)
lr_preds = lr_model.predict(X_test_scaled)
lr_acc   = accuracy_score(y_test, lr_preds)
print(f"\n✅ Logistic Regression Accuracy : {lr_acc * 100:.2f}%")

# Model 2: Decision Tree
dt_model = DecisionTreeClassifier(max_depth=5, random_state=42)
dt_model.fit(X_train, y_train)
dt_preds = dt_model.predict(X_test)
dt_acc   = accuracy_score(y_test, dt_preds)
print(f"✅ Decision Tree Accuracy       : {dt_acc * 100:.2f}%")

# ── 4. DETAILED EVALUATION ─────────────────────────────────────
print("\n--- Classification Report: Logistic Regression ---")
print(classification_report(y_test, lr_preds, target_names=['Safe', 'At Risk']))

print("--- Classification Report: Decision Tree ---")
print(classification_report(y_test, dt_preds, target_names=['Safe', 'At Risk']))

# ── 5. VISUALIZATIONS ──────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Student Attendance Risk Predictor - Model Results', fontsize=14, fontweight='bold')

# Plot 1: Class Distribution
ax1 = axes[0, 0]
counts = df['at_risk'].value_counts()
bars = ax1.bar(['Safe (0)', 'At Risk (1)'], counts.values, color=['#2ecc71', '#e74c3c'], edgecolor='black')
ax1.set_title('Class Distribution in Dataset')
ax1.set_ylabel('Number of Records')
for bar, count in zip(bars, counts.values):
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
             str(count), ha='center', fontweight='bold')

# Plot 2: Confusion Matrix - Logistic Regression
ax2 = axes[0, 1]
cm_lr = confusion_matrix(y_test, lr_preds)
disp = ConfusionMatrixDisplay(confusion_matrix=cm_lr, display_labels=['Safe', 'At Risk'])
disp.plot(ax=ax2, colorbar=False, cmap='Blues')
ax2.set_title(f'Logistic Regression\nAccuracy: {lr_acc*100:.2f}%')

# Plot 3: Confusion Matrix - Decision Tree
ax3 = axes[1, 0]
cm_dt = confusion_matrix(y_test, dt_preds)
disp2 = ConfusionMatrixDisplay(confusion_matrix=cm_dt, display_labels=['Safe', 'At Risk'])
disp2.plot(ax=ax3, colorbar=False, cmap='Oranges')
ax3.set_title(f'Decision Tree\nAccuracy: {dt_acc*100:.2f}%')

# Plot 4: Model Accuracy Comparison
ax4 = axes[1, 1]
models = ['Logistic Regression', 'Decision Tree']
accuracies = [lr_acc * 100, dt_acc * 100]
colors = ['#3498db', '#e67e22']
bars = ax4.bar(models, accuracies, color=colors, edgecolor='black')
ax4.set_ylim(0, 110)
ax4.set_title('Model Accuracy Comparison')
ax4.set_ylabel('Accuracy (%)')
for bar, acc in zip(bars, accuracies):
    ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
             f'{acc:.2f}%', ha='center', fontweight='bold')

plt.tight_layout()
plt.savefig('/mnt/user-data/outputs/model_results.png', dpi=150, bbox_inches='tight')
plt.close()
print("\n✅ Visualization saved: model_results.png")

# ── 6. FEATURE IMPORTANCE (Decision Tree) ─────────────────────
print("\n--- Feature Importance (Decision Tree) ---")
feat_imp = pd.Series(dt_model.feature_importances_, index=FEATURES).sort_values(ascending=False)
print(feat_imp)

plt.figure(figsize=(8, 5))
feat_imp.plot(kind='bar', color='#9b59b6', edgecolor='black')
plt.title('Feature Importance - Decision Tree')
plt.ylabel('Importance Score')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig('/mnt/user-data/outputs/feature_importance.png', dpi=150, bbox_inches='tight')
plt.close()
print("✅ Feature importance chart saved: feature_importance.png")

# ── 7. SAMPLE PREDICTION ───────────────────────────────────────
print("\n--- Sample Prediction ---")
print("Predicting for a new student...")

# A student who attended 28 out of 40 classes (70%) → should be At Risk
sample = pd.DataFrame([{
    'classes_attended': 28,
    'total_classes': 40,
    'month': 3,
    'day_of_week': 0,
    'after_holiday': 1,
    'subject_encoded': 0
}])

sample_scaled = scaler.transform(sample)
prediction = lr_model.predict(sample_scaled)[0]
probability = lr_model.predict_proba(sample_scaled)[0]

print(f"  Classes Attended : 28 / 40")
print(f"  Attendance %     : 70%")
print(f"  Prediction       : {'⚠️  AT RISK' if prediction == 1 else '✅ SAFE'}")
print(f"  Confidence       : {max(probability)*100:.1f}%")

print("\n" + "=" * 55)
print("  Training Complete!")
print("=" * 55)
