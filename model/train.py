import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix, precision_recall_fscore_support
from xgboost import XGBClassifier
import joblib, json, os
import sklearn, xgboost
from datetime import datetime, timezone

DATA_PATH = os.getenv('DATA_PATH', 'data/creditcard.csv')
OUTPUT_DIR = os.getenv('MODEL_OUTPUT_DIR', 'model')

print("="*60)
print("FRAUD DETECTION MODEL TRAINING")
print("="*60)

print("\nLoading dataset...")
df = pd.read_csv(DATA_PATH)
print(f"   Shape: {df.shape}")
print(f"   Fraud cases: {df['Class'].sum()} ({df['Class'].mean()*100:.3f}%)")

print("\nPreparing features...")
feature_cols = [c for c in df.columns if c != 'Class']
X = df[feature_cols]
y = df['Class']
scaler = StandardScaler()
X = X.copy()
X[['Amount','Time']] = scaler.fit_transform(X[['Amount','Time']])
print(f"   Features: {len(feature_cols)}")

print("\nSplitting data...")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print(f"   Train: {len(X_train)} Test: {len(X_test)}")

print("\nHandling class imbalance...")
fraud_count = y_train.sum()
legit_count = len(y_train)-fraud_count
scale_pos_weight = legit_count/fraud_count
print(f"   scale_pos_weight: {scale_pos_weight:.1f}")

print("\nTraining XGBoost...")
model = XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.1, scale_pos_weight=scale_pos_weight, use_label_encoder=False, eval_metric='auc', random_state=42, n_jobs=-1)
model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)
print("   Training complete ✅")

print("\nEvaluating...")
y_pred_proba = model.predict_proba(X_test)[:,1]
y_pred = (y_pred_proba>=0.5).astype(int)
auc_roc = roc_auc_score(y_test, y_pred_proba)
print(f"   AUC-ROC: {auc_roc:.4f}")
print(classification_report(y_test, y_pred, target_names=['Legit','Fraud']))
cm = confusion_matrix(y_test, y_pred)
print(f"   TN:{cm[0,0]} FP:{cm[0,1]} FN:{cm[1,0]} TP:{cm[1,1]}")

print("\nTop 10 Important:")
imp = pd.DataFrame({'feature':feature_cols, 'importance':model.feature_importances_}).sort_values('importance', ascending=False)
for _, r in imp.head(10).iterrows():
    print(f"   {r['feature']}: {r['importance']:.4f}")

# ── SAVE + METADATA ──
print("\nSaving model...")
precision, recall, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='binary')
metadata = {
    'model_type':'XGBClassifier',
    'trained_at':datetime.now(timezone.utc).isoformat(),
    'features':feature_cols,
    'scaled_features':['Amount','Time'],
    'n_features':len(feature_cols),
    'threshold':0.5,
    'metrics':{'auc_roc':round(float(auc_roc),4),'precision':round(float(precision),4),'recall':round(float(recall),4),'f1':round(float(f1),4),'fpr':round(float(cm[0,1]/(cm[0,0]+cm[0,1])),6)},
    'n_estimators':100,'max_depth':6,'learning_rate':0.1,'scale_pos_weight':round(float(scale_pos_weight),2),
    'train_size':int(len(X_train)),'test_size':int(len(X_test)),'fraud_rate_train':round(float(y_train.mean()),6),
    'versions':{'xgboost':xgboost.__version__,'scikit-learn':sklearn.__version__,'pandas':pd.__version__,'numpy':np.__version__}
}
os.makedirs(OUTPUT_DIR, exist_ok=True)
joblib.dump(model, os.path.join(OUTPUT_DIR, 'fraud_model.pkl'))
joblib.dump(scaler, os.path.join(OUTPUT_DIR, 'scaler.pkl'))
with open(os.path.join(OUTPUT_DIR, 'metadata.json'),'w') as f:
    json.dump(metadata, f, indent=2)

# contract check
_scaler = joblib.load(os.path.join(OUTPUT_DIR, 'scaler.pkl'))
_model = joblib.load(os.path.join(OUTPUT_DIR, 'fraud_model.pkl'))
assert list(_scaler.feature_names_in_) == metadata['scaled_features']
assert list(_model.get_booster().feature_names) == metadata['features']
print("   Contract OK ✅")