"""
Decision Models for Process+ Metric
===================================

This script trains two XGBoost models:
1. Swing xRV Model: Predicts expected xRV when a batter swings
2. Take xRV Model: Predicts expected xRV when a batter takes

The decision grade is calculated as: actual_choice_xrv - alternative_choice_xrv

Features used (consistent with baseline model):
- platelocheight, platelocside, balls, strikes, pitcherside, batterside, autopitchtype
"""

import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import joblib
import json

# Configuration
RANDOM_STATE = 42
TEST_SIZE = 0.2

# Feature columns (consistent with baseline model - now includes stuff features)
FEATURE_COLS = [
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

# Target column
TARGET_COL = 'xRV'

def load_and_prepare_data(file_path):
    """Load training data and prepare swing/take datasets."""
    print("⚙️ Loading training data...")
    df = pd.read_csv(file_path)
    
    # Define swing vs take based on PitchCall
    swing_calls = ['StrikeSwinging', 'InPlay', 'FoulBallFieldable', 'FoulBallNotFieldable']
    take_calls = ['BallCalled', 'StrikeCalled', 'BallinDirt', 'BallIntentional', 'HitByPitch']
    
    # Create swing indicator
    df['is_swing'] = df['PitchCall'].isin(swing_calls)
    df['is_take'] = df['PitchCall'].isin(take_calls)
    
    # Filter to only swing or take plays (exclude undefined/other)
    df_filtered = df[df['is_swing'] | df['is_take']].copy()
    
    print(f"📊 Total pitches: {len(df)}")
    print(f"📊 Swing/Take pitches: {len(df_filtered)}")
    print(f"📊 Swings: {df_filtered['is_swing'].sum()}")
    print(f"📊 Takes: {df_filtered['is_take'].sum()}")
    
    # Check for missing features
    missing_features = []
    for col in FEATURE_COLS:
        if col not in df_filtered.columns:
            missing_features.append(col)
    
    if missing_features:
        print(f"WARNING: Missing feature columns: {missing_features}")
        print("Available columns:", list(df_filtered.columns))
        return None, None, None
    
    # Split into swing and take datasets
    swing_data = df_filtered[df_filtered['is_swing']].copy()
    take_data = df_filtered[df_filtered['is_take']].copy()
    
    print(f"\nSwing data shape: {swing_data.shape}")
    print(f"Take data shape: {take_data.shape}")
    
    # Check for missing values in features and target
    for dataset_name, dataset in [("Swing", swing_data), ("Take", take_data)]:
        print(f"\n{dataset_name} dataset missing values:")
        missing_info = dataset[FEATURE_COLS + [TARGET_COL]].isnull().sum()
        print(missing_info[missing_info > 0])
    
    return df_filtered, swing_data, take_data

def prepare_categorical_features(df):
    """Prepare categorical features for LightGBM."""
    df_prepared = df.copy()
    
    # Set categorical columns to 'category' dtype (LightGBM handles categorical features natively)
    categorical_features = ['AutoPitchType', 'PitcherThrows', 'BatterSide']
    for col in categorical_features:
        if col in df_prepared.columns:
            df_prepared[col] = df_prepared[col].astype('category')
    
    # Save categories for each categorical feature
    categories_dict = {col: df_prepared[col].cat.categories.tolist() for col in categorical_features if col in df_prepared.columns}
    
    print(f"🔧 Categorical features: {list(categories_dict.keys())}")
    for col, cats in categories_dict.items():
        print(f"  {col}: {cats}")
    
    return df_prepared, categories_dict, categorical_features

def train_model(X_train, X_test, y_train, y_test, model_name, categorical_features):
    """Train a LightGBM model and evaluate performance."""
    print(f"⚙️ Training {model_name} model...")
    
    # LightGBM parameters (matching baseline model)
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
        random_state=RANDOM_STATE,
        verbose=1
    )
    
    # Train model
    lgbm.fit(X_train, y_train, categorical_feature=categorical_features)
    
    # Make predictions
    y_pred_train = lgbm.predict(X_train)
    y_pred_test = lgbm.predict(X_test)
    
    # Calculate metrics
    train_mse = mean_squared_error(y_train, y_pred_train)
    test_mse = mean_squared_error(y_test, y_pred_test)
    train_r2 = r2_score(y_train, y_pred_train)
    test_r2 = r2_score(y_test, y_pred_test)
    
    print(f"{model_name} Model - Test MSE: {test_mse:.4f}")
    print(f"{model_name} Model - Test R²: {test_r2:.4f}")
    print(f"{model_name} Model - Training data shape: {X_train.shape}")
    print(f"{model_name} Model - Test data shape: {X_test.shape}")
    print(f"{model_name} Model - Sample predictions: {y_pred_test[:5]}")
    
    # Feature importance
    print(f"\n{model_name} Feature Importances:")
    for name, importance in zip(X_train.columns, lgbm.feature_importances_):
        print(f"{name}: {importance}")
    
    return lgbm

def save_models(swing_model, take_model, categories_dict):
    """Save trained models and mappings."""
    print("⚙️ Saving models...")
    
    # Save models
    joblib.dump(swing_model, 'models/swing_xrv_model.pkl')
    joblib.dump(take_model, 'models/take_xrv_model.pkl')
    
    # Save categories
    with open('models/decision_models_categories.json', 'w') as f:
        json.dump(categories_dict, f)
    
    print("✅ Models saved successfully!")
    print("✅ swing_xrv_model.pkl")
    print("✅ take_xrv_model.pkl") 
    print("✅ decision_models_categories.json")

def main():
    """Main training pipeline."""
    print("=" * 60)
    print("🎯 TRAINING DECISION MODELS FOR PROCESS+ METRIC")
    print("=" * 60)
    
    # Load data
    df_all, swing_data, take_data = load_and_prepare_data('training data/training_data_with_pitch_diffs.csv')
    
    if df_all is None:
        print("Error loading data. Exiting.")
        return
    
    # Train Swing Model
    print("\n" + "=" * 40)
    print("🏏 SWING XRV MODEL")
    print("=" * 40)
    
    # Prepare categorical features for swing data
    swing_prepared, categories_dict, categorical_features = prepare_categorical_features(swing_data)
    
    # Remove rows with missing values
    swing_clean = swing_prepared.dropna(subset=FEATURE_COLS + [TARGET_COL])
    print(f"📊 Swing data after removing missing values: {len(swing_clean)}")
    
    if len(swing_clean) == 0:
        print("❌ No clean swing data available. Exiting.")
        return
    
    # Prepare features and target
    X_swing = swing_clean[FEATURE_COLS]
    y_swing = swing_clean[TARGET_COL]
    
    # Train-test split
    X_swing_train, X_swing_test, y_swing_train, y_swing_test = train_test_split(
        X_swing, y_swing, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    
    # Train swing model
    swing_model = train_model(
        X_swing_train, X_swing_test, y_swing_train, y_swing_test, "Swing", categorical_features
    )
    
    # Train Take Model
    print("\n" + "=" * 40)
    print("👁️ TAKE XRV MODEL")
    print("=" * 40)
    
    # Prepare categorical features for take data (use same categories)
    take_prepared, _, _ = prepare_categorical_features(take_data)
    
    # Remove rows with missing values
    take_clean = take_prepared.dropna(subset=FEATURE_COLS + [TARGET_COL])
    print(f"📊 Take data after removing missing values: {len(take_clean)}")
    
    if len(take_clean) == 0:
        print("❌ No clean take data available. Exiting.")
        return
    
    # Prepare features and target
    X_take = take_clean[FEATURE_COLS]
    y_take = take_clean[TARGET_COL]
    
    # Train-test split
    X_take_train, X_take_test, y_take_train, y_take_test = train_test_split(
        X_take, y_take, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    
    # Train take model
    take_model = train_model(
        X_take_train, X_take_test, y_take_train, y_take_test, "Take", categorical_features
    )
    
    # Save models
    save_models(swing_model, take_model, categories_dict)
    
    # Summary statistics
    print("\n" + "=" * 60)
    print("🎉 TRAINING SUMMARY")
    print("=" * 60)
    print(f"📊 Total pitches processed: {len(df_all)}")
    print(f"🏏 Swing model trained on: {len(swing_clean)} pitches")
    print(f"👁️ Take model trained on: {len(take_clean)} pitches")
    print(f"💾 Models saved to: /models/")
    
    print("\n🔄 Next steps:")
    print("1. Run contact_models.py to train contact outcome models")
    print("2. Use process_plus_calculator.py to combine all models")
    
    print(f"\n🎯 Decision models built successfully!")

if __name__ == "__main__":
    main()
