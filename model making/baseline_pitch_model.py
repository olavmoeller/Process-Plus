import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import train_test_split

from sklearn.metrics import mean_squared_error, r2_score
import joblib
import numpy as np
import json
import os

# Load dataset
df = pd.read_csv('training data/training_data_with_pitch_diffs.csv')

print("⚙️ Preparing features and target for combined pitching model...")

# Define features for combined pitching model (stuff + location)
feature_cols = [
    # Stuff features (physical pitch characteristics)
    'RelSpeed', 
    'SpinRate',
    'SpinAxis',
    'Extension',
    'a_horz', 
    'a_vert', 
    'RelHeight',
    'RelSide',
    'SpeedDiff',
    'HBreakDiff', 
    'VBreakDiff',
    # Location features
    'PlateLocHeight',
    'PlateLocSide',
    'Balls',
    'Strikes',
    'AutoPitchType',
    'PitcherThrows',
    'BatterSide'
]

# Drop missing values
required_cols = feature_cols + ['xRV']
df = df.dropna(subset=required_cols)

print(f"📊 Dataset shape after dropping missing values: {df.shape}")
print(f"🎯 Target variable: xRV (combined pitching model)")
print(f"🔧 Features: {len(feature_cols)} features (stuff + location)")
print(f"   Stuff features: {[f for f in feature_cols if f not in ['PlateLocHeight', 'PlateLocSide', 'Balls', 'Strikes', 'AutoPitchType', 'PitcherThrows', 'BatterSide']]}")
print(f"   Location features: {[f for f in feature_cols if f in ['PlateLocHeight', 'PlateLocSide', 'Balls', 'Strikes', 'AutoPitchType', 'PitcherThrows', 'BatterSide']]}")

# Set categorical columns to 'category' dtype
categorical_features = ['AutoPitchType', 'PitcherThrows', 'BatterSide']
for col in categorical_features:
    df[col] = df[col].astype('category')

# No scaling needed for LightGBM - tree-based models are scale-invariant

X = df[feature_cols]
y = df['xRV']

# Note: xRV mean/std will be calculated from league data in leaderboard script

# Categories are saved by decision_models.py - no need to duplicate here

# No scaler needed - removed for simplicity

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("⚙️ Training the combined pitching model...")
lgbm = lgb.LGBMRegressor(
    n_estimators=1000,
    learning_rate=0.01,
    num_leaves=31,
    max_depth=-1,
    min_child_samples=20,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_alpha=0.1,
    reg_lambda=0.2,
    force_row_wise=True,
    random_state=42,
    verbose=1
)
lgbm.fit(X_train, y_train, categorical_feature=categorical_features)

# Evaluate
y_pred_train = lgbm.predict(X_train)
y_pred_test = lgbm.predict(X_test)

mse = mean_squared_error(y_test, y_pred_test)
r2 = r2_score(y_test, y_pred_test)

print(f"Combined Pitching Model - Test MSE: {mse:.4f}")
print(f"Combined Pitching Model - Test R²: {r2:.4f}")
print(f"Combined Pitching Model - Training data shape: {X_train.shape}")
print(f"Combined Pitching Model - Test data shape: {X_test.shape}")
print(f"Combined Pitching Model - Sample predictions: {y_pred_test[:5]}")

# Print feature importances
print("\nFeature Importances:")
for name, importance in zip(X_train.columns, lgbm.feature_importances_):
    print(f"{name}: {importance}")

# Save the model
model_filename = 'models/baseline_pitch_xrv_model.pkl'
joblib.dump(lgbm, model_filename)
print(f"✅ Combined pitching model saved as {model_filename}")

print(f"\n🎉 Combined pitching model built successfully!")
print(f"📊 This model combines:")
print(f"   - Stuff features (velocity, spin, movement, differentials)")
print(f"   - Location features (plate location, count, pitch/batter context)")
print(f"   - Should capture pitchers who throw good pitches to good locations")
