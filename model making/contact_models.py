"""
Batted Ball Model for Process+ Metric
====================================

This script trains the batted ball classification model:
- Batted Ball Model: Predicts P(out, single, double, triple, HR) given contact

Features used (consistent with other models):
- platelocheight, platelocside, balls, strikes, pitcherside, batterside, autopitchtype

Note: We don't need a contact outcome model (miss/foul/contact) because those
probabilities are already encoded in the swing xRV model we trained previously.
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import joblib

# Configuration
RANDOM_STATE = 42
TEST_SIZE = 0.2

# Feature columns (consistent with other models - now includes stuff features)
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

def load_and_prepare_contact_data(file_path):
    """Load training data and prepare batted ball dataset."""
    print("⚙️ Loading training data for batted ball model...")
    data = pd.read_csv(file_path)
    
    # Training is just on balls in play, with a known result (same as xwOBA model)
    BIP = data[data['PitchCall'] == 'InPlay']
    BIP = BIP[BIP['PlayResult'] != 'Undefined']
    
    print(f"📊 Total pitches: {len(data)}")
    print(f"📊 Balls in play: {len(BIP)}")
    
    # Define a 'Total Bases' column to define batted ball outcomes (same as xwOBA model)
    conditions_tb = [(BIP['PlayResult']=='Single'),
                     (BIP['PlayResult']=='Double'),
                     (BIP['PlayResult']=='Triple'),
                     (BIP['PlayResult']=='HomeRun')]
    
    # Assign 'Total Bases' value to each condition
    choices_tb = [1, 2, 3, 4]
    
    # Assign Total Base Value to batted ball events. 0 for all field outs
    BIP['tb'] = np.select(conditions_tb, choices_tb, default=0)
    
    print(f"📊 Total bases distribution:")
    print(BIP['tb'].value_counts().sort_index())
    
    # Check for missing features
    missing_features = []
    for col in FEATURE_COLS:
        if col not in BIP.columns:
            missing_features.append(col)
    
    if missing_features:
        print(f"⚠️ WARNING: Missing feature columns: {missing_features}")
        print("Available columns:", list(BIP.columns))
        return None
    
    # Check for missing values in features
    print(f"\nContact data missing values:")
    missing_info = BIP[FEATURE_COLS + ['tb']].isnull().sum()
    print(missing_info[missing_info > 0])
    
    return BIP

def prepare_features(df):
    """Prepare features for RandomForest (handles categorical features automatically)."""
    # RandomForest can handle categorical features by converting to dummy variables
    df_prepared = df.copy()
    
    # Convert categorical columns to dummy variables
    categorical_features = ['AutoPitchType', 'PitcherThrows', 'BatterSide']
    df_prepared = pd.get_dummies(df_prepared, columns=categorical_features, drop_first=True)
    
    # Get the new feature columns after dummy encoding
    # Include all numeric stuff features directly, plus dummy-encoded categorical features
    numeric_features = [
        'RelSpeed', 'SpinRate', 'SpinAxis', 'Extension', 'a_horz', 'a_vert', 
        'RelHeight', 'RelSide', 'SpeedDiff', 'HBreakDiff', 'VBreakDiff',
        'PlateLocHeight', 'PlateLocSide', 'Balls', 'Strikes'
    ]
    
    # Get dummy-encoded categorical features
    categorical_dummy_features = [col for col in df_prepared.columns 
                                 if any(col.startswith(cat + '_') for cat in categorical_features)]
    
    # Combine all features
    feature_columns = [col for col in (numeric_features + categorical_dummy_features) 
                      if col in df_prepared.columns]
    
    print(f"🔧 Final features after encoding: {len(feature_columns)} features")
    print(f"🔧 Feature columns: {feature_columns}")
    
    return df_prepared, feature_columns

def train_batted_ball_model(X_train, X_test, y_train, y_test):
    """Train a RandomForest classification model (same as xwOBA model)."""
    print(f"⚙️ Training Batted Ball model...")
    
    # Create a Random Forest Classifier with balanced class weights
    model = RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, class_weight='balanced')
    
    # Train the model
    model.fit(X_train, y_train)
    
    # Make predictions on the testing data
    y_pred = model.predict(X_test)
    
    # Evaluate the performance of the model
    classification_rep = classification_report(y_test, y_pred, zero_division=1)
    
    # Print the results
    print("\nClassification Report:\n", classification_rep)
    
    print(f"📊 Training data shape: {X_train.shape}")
    print(f"📊 Test data shape: {X_test.shape}")
    
    # Get probability predictions for debugging
    y_pred_proba = model.predict_proba(X_test)
    
    # Print sample probabilities
    print(f"\n🔍 Sample Probability Predictions:")
    print("Format: [P(0 bases), P(1 base), P(2 bases), P(3 bases), P(4 bases)]")
    for i in range(min(10, len(y_pred_proba))):
        actual = y_test.iloc[i]
        probs = y_pred_proba[i]
        print(f"Actual: {actual} bases, Probabilities: {[f'{p:.3f}' for p in probs]}")
    
    # Print probability distribution statistics
    print(f"\n📊 Probability Distribution Stats:")
    prob_means = y_pred_proba.mean(axis=0)
    prob_stds = y_pred_proba.std(axis=0)
    for i, (mean_prob, std_prob) in enumerate(zip(prob_means, prob_stds)):
        print(f"P({i} bases): mean={mean_prob:.3f}, std={std_prob:.3f}")
    
    return model

def save_model(batted_ball_model):
    """Save trained model (same as xwOBA model)."""
    print("⚙️ Saving model...")
    
    # Save the trained model to a file (same as xwOBA model)
    joblib.dump(batted_ball_model, 'models/batted_ball_model.pkl')
    
    print("✅ Model saved successfully!")
    print("✅ batted_ball_model.pkl")

def main():
    """Main training pipeline."""
    print("=" * 60)
    print("⚾ TRAINING BATTED BALL MODEL FOR PROCESS+ METRIC")
    print("=" * 60)
    
    # Load data
    BIP = load_and_prepare_contact_data('training data/training_data_with_pitch_diffs.csv')
    
    if BIP is None:
        print("❌ Error loading data. Exiting.")
        return
    
    # Train Batted Ball Model
    print("\n" + "=" * 50)
    print("⚾ BATTED BALL MODEL (total bases: 0,1,2,3,4)")
    print("=" * 50)
    
    # Prepare features for contact data
    BIP_prepared, feature_columns = prepare_features(BIP)
    
    # Making sure anything with errors in features/target is dropped (same as xwOBA model)
    BIP_Train = BIP_prepared.dropna(subset=feature_columns + ['tb'])
    print(f"📊 Batted ball data after cleaning: {len(BIP_Train)}")
    
    if len(BIP_Train) == 0:
        print("❌ No clean batted ball data available. Exiting.")
        return
    
    # Define feature data and target data as X and y (same as xwOBA model)
    X = BIP_Train[feature_columns]
    y = BIP_Train['tb']
    
    print(f"📊 Total bases distribution:")
    print(y.value_counts().sort_index())
    
    # Split the data into training and testing sets (same as xwOBA model)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    
    # Train batted ball model
    batted_ball_model = train_batted_ball_model(X_train, X_test, y_train, y_test)
    
    # Save model
    save_model(batted_ball_model)
    
    # Summary statistics
    print("\n" + "=" * 60)
    print("🎉 TRAINING SUMMARY")
    print("=" * 60)
    print(f"📊 Total balls in play processed: {len(BIP_Train)}")
    print(f"⚾ Batted ball model trained on: {len(BIP_Train)} contacts")
    print(f"💾 Model saved to: models/")
    
    print("\n🔄 Next steps:")
    print("1. Use process_plus_calculator.py to combine all models")
    print("2. Test the full Process+ metric on sample pitches")
    
    print(f"\n⚾ Batted ball model built successfully!")

if __name__ == "__main__":
    main()
