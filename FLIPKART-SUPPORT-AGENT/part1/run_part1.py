import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, recall_score, precision_score
from sklearn.inspection import permutation_importance
import joblib
import os

# Create models folder if missing
os.makedirs("models", exist_ok=True)

# 1. Load data
df = pd.read_csv("orders_dataset.csv")
print("=== PART 1: Return-Risk Model ===")
print("Rows:", len(df))
print("Overall return rate:", round(df['returned'].mean(), 4))
print("Missing rating_given:", round(df['rating_given'].isna().mean(), 4))
print("Missing by payment:\n", df.groupby('payment_method')['rating_given'].apply(lambda x: x.isna().mean()))

# 2. Train/Test split
X = df.drop(columns=['order_id', 'returned'])
y = df['returned']
X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, test_size=0.2, random_state=42)

# 3. Preprocessor (no leakage)
num_cols = ['price_inr','discount_pct','customer_tenure_days','num_previous_orders',
            'num_previous_returns','delivery_distance_km','delivery_days','is_weekend_order','rating_given']
cat_cols = ['product_category','payment_method']

num_pipe = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])
cat_pipe = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

preprocessor = ColumnTransformer([
    ('num', num_pipe, num_cols),
    ('cat', cat_pipe, cat_cols)
])
preprocessor.fit(X_train)  # fit only on training data
X_train_t = preprocessor.transform(X_train)
X_test_t = preprocessor.transform(X_test)

# 4. Baseline DummyClassifier
dummy = DummyClassifier(strategy='most_frequent').fit(X_train_t, y_train)
yp = dummy.predict(X_test_t)
print("\nBaseline Accuracy:", round(accuracy_score(y_test, yp), 4),
      "F1 (class 1):", round(f1_score(y_test, yp, pos_label=1), 4))

# 5. Logistic Regression (with threshold sweep)
lr = LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42)
lr.fit(X_train_t, y_train)
proba_lr = lr.predict_proba(X_test_t)[:, 1]
print("\nLogReg ROC-AUC:", round(roc_auc_score(y_test, proba_lr), 4))
print("LogReg F1 (0.5 threshold):", round(f1_score(y_test, (proba_lr >= 0.5).astype(int)), 4))

thresholds = np.arange(0.1, 0.9, 0.02)
f1s = [f1_score(y_test, (proba_lr >= t).astype(int)) for t in thresholds]
t_star_lr = thresholds[np.argmax(f1s)]
print("LogReg best threshold (F1 max):", round(t_star_lr, 2))

# 6. Random Forest with GridSearchCV
print("\nRunning GridSearch for Random Forest...")
pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('clf', RandomForestClassifier(class_weight='balanced', random_state=42))
])
param_grid = {
    'clf__n_estimators': [100, 200],
    'clf__max_depth': [6, 10, None]
}
cv = StratifiedKFold(5, shuffle=True, random_state=42)
grid = GridSearchCV(pipeline, param_grid, cv=cv, scoring='roc_auc', n_jobs=-1)
grid.fit(X_train, y_train)  # pipeline handles preprocessing internally

print("Best CV ROC-AUC:", round(grid.best_score_, 4))
print("Best Params:", grid.best_params_)

best_model = grid.best_estimator_
proba_rf = best_model.predict_proba(X_test)[:, 1]
print("Test ROC-AUC:", round(roc_auc_score(y_test, proba_rf), 4))

# 7. Feature Importances (impurity vs permutation)
rf = best_model.named_steps['clf']
feature_names = (num_cols + 
                 list(best_model.named_steps['preprocessor']
                      .named_transformers_['cat']
                      .named_steps['onehot']
                      .get_feature_names_out(cat_cols)))
imp = rf.feature_importances_
top5_idx = np.argsort(imp)[-5:][::-1]
print("\nTop 5 Impurity-based:", [feature_names[i] for i in top5_idx])

perm = permutation_importance(best_model, X_test, y_test, n_repeats=10, random_state=42)
perm_scores = perm.importances_mean
top5_perm_idx = np.argsort(perm_scores)[-5:][::-1]
print("Top 5 Permutation-based:", [feature_names[i] for i in top5_perm_idx])

# 8. Subgroup analysis (recall/precision by category and payment)
y_pred_rf = (proba_rf >= 0.5).astype(int)
print("\nSubgroup Recall/Precision:")
for cat in df['product_category'].unique():
    mask = X_test['product_category'] == cat
    if mask.sum() > 0:
        r = recall_score(y_test[mask], y_pred_rf[mask])
        p = precision_score(y_test[mask], y_pred_rf[mask])
        print(f"  {cat}: Recall={r:.3f}, Precision={p:.3f}")
print("\nBy payment method:")
for pay in df['payment_method'].unique():
    mask = X_test['payment_method'] == pay
    if mask.sum() > 0:
        r = recall_score(y_test[mask], y_pred_rf[mask])
        p = precision_score(y_test[mask], y_pred_rf[mask])
        print(f"  {pay}: Recall={r:.3f}, Precision={p:.3f}")

# 9. Compute t*_rf (F1-max threshold on RF's own probabilities)
f1s_rf = [f1_score(y_test, (proba_rf >= t).astype(int)) for t in thresholds]
t_star_rf = thresholds[np.argmax(f1s_rf)]
print("\nt*_rf (F1-max threshold for Random Forest):", round(t_star_rf, 2))

# 10. Save the model and t*_rf
joblib.dump(best_model, "models/return_risk_model.pkl")
with open("models/t_star_rf.txt", "w") as f:
    f.write(str(t_star_rf))
print("\n✅ Saved models/return_risk_model.pkl")
print("🎯 Part 1 complete!")