"""
Process+ Metric Calculator
=========================

This script calculates the Process+ metric for baseball pitches by:
1. Loading trained models and lookup tables
2. Applying predictions to pitch data
3. Calculating decision, contact, and power values
4. Saving enhanced dataset with Process+ components

Efficiency optimizations:
- Vectorized operations where possible
- Batch model predictions
- Efficient pandas operations
"""

import pandas as pd
import numpy as np
import joblib
import json
import tkinter as tk
from tkinter import filedialog, messagebox
import os

class ProcessPlusCalculator:
    def __init__(self):
        self.models = {}
        self.lookup_tables = {}
        self.feature_cols = [
            # Stuff features (physical pitch characteristics)
            'RelSpeed', 'SpinRate', 'SpinAxis', 'Extension', 'a_horz', 'a_vert', 
            'RelHeight', 'RelSide', 'SpeedDiff', 'HBreakDiff', 'VBreakDiff',
            # Location features
            'PlateLocHeight', 'PlateLocSide', 'Balls', 'Strikes',
            'AutoPitchType', 'PitcherThrows', 'BatterSide'
        ]
        
    def load_models_and_tables(self):
        """Load all models and lookup tables efficiently."""
        print("🔄 Loading models and lookup tables...")
        
        # Use absolute path from script location
        script_dir = os.path.dirname(os.path.abspath(__file__))
        models_dir = os.path.join(os.path.dirname(script_dir), 'models')
        
        # Load models
        model_files = {
            'baseline': 'baseline_pitch_xrv_model.pkl',
            'swing': 'swing_xrv_model.pkl', 
            'take': 'take_xrv_model.pkl',
            'location_total_bases': 'batted_ball_model.pkl',
            'evla_total_bases': 'total_bases_from_evla_model_calibrated.pkl'
        }
        
        for name, filename in model_files.items():
            path = os.path.join(models_dir, filename)
            if os.path.exists(path):
                self.models[name] = joblib.load(path)
                print(f"✅ Loaded {name} model")
            else:
                raise FileNotFoundError(f"❌ Model not found: {path}")
        
        # Load lookup tables
        lookup_files = {
            'actual_results': 'xrv_actual_results_lookup_table_corrected.csv',
            'discrete': 'xrv_discrete_lookup_table_corrected.csv'
        }
        
        for name, filename in lookup_files.items():
            path = os.path.join(models_dir, filename)
            if os.path.exists(path):
                self.lookup_tables[name] = pd.read_csv(path)
                print(f"✅ Loaded {name} lookup table")
            else:
                raise FileNotFoundError(f"❌ Lookup table not found: {path}")
        
        # Load decision models categories
        categories_path = os.path.join(models_dir, 'decision_models_categories.json')
        if os.path.exists(categories_path):
            try:
                with open(categories_path, 'r') as f:
                    self.categories = json.load(f)
                print("✅ Loaded categorical feature mappings")
            except Exception as e:
                print(f"⚠️ Error loading categories: {e}")
                self.categories = {}
        else:
            print("⚠️ Categories file not found - using default categorical handling")
            self.categories = {}
        
        # Load league statistics for Process+ calculations
        league_stats_path = os.path.join(os.path.dirname(script_dir), 'application and leaderboards', 'league_process_plus_stats.json')
        if os.path.exists(league_stats_path):
            try:
                with open(league_stats_path, 'r') as f:
                    self.league_stats = json.load(f)
                print("✅ Loaded league statistics for Process+ scaling")
            except Exception as e:
                print(f"⚠️ Error loading league statistics: {e}")
                self.league_stats = None
        else:
            print("⚠️ League statistics not found - Process+ scaling will be skipped")
            self.league_stats = None
            
    def prepare_features_for_lgbm(self, df):
        """Prepare features for LightGBM models (baseline, swing, take)."""
        df_prepared = df.copy()
        
        # Set categorical columns to 'category' dtype for LightGBM
        categorical_features = ['AutoPitchType', 'PitcherThrows', 'BatterSide']
        for col in categorical_features:
            if col in df_prepared.columns:
                df_prepared[col] = df_prepared[col].astype('category')
                # Set categories to match training data
                if col in self.categories:
                    df_prepared[col] = df_prepared[col].cat.set_categories(self.categories[col])
        
        return df_prepared[self.feature_cols]
    
    def prepare_features_for_rf(self, df):
        """Prepare features for RandomForest models (location total bases)."""
        df_prepared = df.copy()
        
        # Convert categorical columns to dummy variables (same as training)
        categorical_features = ['AutoPitchType', 'PitcherThrows', 'BatterSide']
        df_prepared = pd.get_dummies(df_prepared, columns=categorical_features, drop_first=True)
        
        # Get feature columns that match training - need to handle missing categories
        feature_columns = [col for col in df_prepared.columns if any(col.startswith(feat) for feat in self.feature_cols)]
        
        # Include all numeric stuff features directly, plus dummy-encoded categorical features
        numeric_features = [
            'RelSpeed', 'SpinRate', 'SpinAxis', 'Extension', 'a_horz', 'a_vert', 
            'RelHeight', 'RelSide', 'SpeedDiff', 'HBreakDiff', 'VBreakDiff',
            'PlateLocHeight', 'PlateLocSide', 'Balls', 'Strikes'
        ]
        
        # Expected categorical dummy features (based on training data)
        expected_categorical_features = [
            'AutoPitchType_Curveball', 'AutoPitchType_Cutter', 'AutoPitchType_Four-Seam',
            'AutoPitchType_Other', 'AutoPitchType_Sinker', 'AutoPitchType_Slider', 
            'AutoPitchType_Splitter', 'PitcherThrows_Left', 'PitcherThrows_Right',
            'BatterSide_RIght', 'BatterSide_Right', 'BatterSide_Undefined'
        ]
        
        expected_features = numeric_features + expected_categorical_features
        
        # Create a dataframe with all expected features
        result_df = pd.DataFrame(index=df_prepared.index)
        
        for feature in expected_features:
            if feature in df_prepared.columns:
                result_df[feature] = df_prepared[feature]
            else:
                # Missing categorical dummy - set to 0
                result_df[feature] = 0
        
        return result_df
    
    def create_count_column(self, df):
        """Create count column in format expected by lookup tables (C_balls-strikes)."""
        return 'C_' + df['Balls'].astype(int).astype(str) + '-' + df['Strikes'].astype(int).astype(str)
    
    def calculate_missing_features(self, df):
        """Calculate missing stuff features from raw TrackMan data."""
        df_processed = df.copy()
        
        print("🔧 Calculating missing stuff features...")
        
        # Calculate a_horz and a_vert from velocity and acceleration components
        if all(col in df.columns for col in ['vx0', 'vy0', 'vz0', 'ax0', 'ay0', 'az0']):
            print("  - Calculating a_horz and a_vert from velocity/acceleration components...")
            
            def transform_accelerations(vx, vy, vz, ax, ay, az):
                v_mag = np.sqrt(vx**2 + vy**2 + vz**2)
                tang_x = vx / v_mag
                tang_y = vy / v_mag
                tang_z = vz / v_mag

                temp_x = 0
                temp_y = 0
                temp_z = 1

                horz_x = temp_y * tang_z - temp_z * tang_y
                horz_y = temp_z * tang_x - temp_x * tang_z
                horz_z = temp_x * tang_y - temp_y * tang_x

                horz_mag = np.sqrt(horz_x**2 + horz_y**2 + horz_z**2)
                horz_x /= horz_mag
                horz_y /= horz_mag
                horz_z /= horz_mag

                vert_x = tang_y * horz_z - tang_z * horz_y
                vert_y = tang_z * horz_x - tang_x * horz_z
                vert_z = tang_x * horz_y - tang_y * horz_x

                a_tang = ax * tang_x + ay * tang_y + az * tang_z
                a_horz = ax * horz_x + ay * horz_y + az * horz_z
                a_vert = ax * vert_x + ay * vert_y + az * vert_z

                return a_horz, a_vert
            
            a_horz, a_vert = transform_accelerations(
                df_processed['vx0'].values,
                df_processed['vy0'].values,
                df_processed['vz0'].values,
                df_processed['ax0'].values,
                df_processed['ay0'].values,
                df_processed['az0'].values
            )
            
            df_processed['a_horz'] = a_horz
            df_processed['a_vert'] = a_vert
            print("    ✅ Calculated a_horz and a_vert")
        
        # Calculate differential features
        if 'PitcherId' in df.columns and all(col in df_processed.columns for col in ['RelSpeed', 'a_horz', 'a_vert']):
            print("  - Calculating pitch differentials...")
            
            # Identify fastball types
            fastball_types = ['Four-Seam', 'Sinker', 'Cutter']
            fastballs = df_processed[df_processed['AutoPitchType'].isin(fastball_types)]
            
            if len(fastballs) > 0:
                # Calculate pitcher fastball averages
                fastball_counts = (
                    fastballs.groupby(['PitcherId', 'AutoPitchType'])
                    .size()
                    .reset_index(name='Count')
                    .sort_values(['PitcherId', 'Count'], ascending=[True, False])
                    .drop_duplicates(subset='PitcherId', keep='first')
                )
                
                fb_averages = (
                    fastballs.merge(fastball_counts[['PitcherId', 'AutoPitchType']], on=['PitcherId', 'AutoPitchType'])
                    .groupby('PitcherId')
                    .agg({
                        'RelSpeed': 'mean',
                        'a_horz': 'mean',
                        'a_vert': 'mean'
                    })
                    .rename(columns={
                        'RelSpeed': 'AvgFastballSpeed',
                        'a_horz': 'AvgFastballHAcc',
                        'a_vert': 'AvgFastballVAcc'
                    })
                    .reset_index()
                )
                
                # Merge averages
                df_processed = df_processed.merge(fb_averages, on='PitcherId', how='left')
                
                # Fallback to fastest pitch if no fastball
                idxmax_rel_speed = df_processed.groupby('PitcherId')['RelSpeed'].idxmax().dropna()
                fastest_pitch = df_processed.loc[idxmax_rel_speed][['PitcherId', 'RelSpeed', 'a_horz', 'a_vert']].rename(
                    columns={
                        'RelSpeed': 'FastestPitchSpeed',
                        'a_horz': 'FastestHAcc',
                        'a_vert': 'FastestVAcc'
                    }
                )
                
                df_processed = df_processed.merge(fastest_pitch, on='PitcherId', how='left')
                
                # Fill missing averages
                df_processed['AvgFastballSpeed'] = df_processed['AvgFastballSpeed'].fillna(df_processed['FastestPitchSpeed'])
                df_processed['AvgFastballHAcc'] = df_processed['AvgFastballHAcc'].fillna(df_processed['FastestHAcc'])
                df_processed['AvgFastballVAcc'] = df_processed['AvgFastballVAcc'].fillna(df_processed['FastestVAcc'])
                
                # Calculate differentials
                df_processed['SpeedDiff'] = df_processed['RelSpeed'] - df_processed['AvgFastballSpeed']
                df_processed['HBreakDiff'] = df_processed['a_horz'] - df_processed['AvgFastballHAcc']
                df_processed['VBreakDiff'] = df_processed['a_vert'] - df_processed['AvgFastballVAcc']
                
                print("    ✅ Calculated SpeedDiff, HBreakDiff, VBreakDiff")
            else:
                print("    ⚠️ No fastballs found - using zero differentials")
                df_processed['SpeedDiff'] = 0
                df_processed['HBreakDiff'] = 0
                df_processed['VBreakDiff'] = 0
        
        return df_processed
    
    def lookup_xrv_vectorized(self, counts, outcomes, table_name):
        """Vectorized lookup of xRV values from lookup tables."""
        lookup_table = self.lookup_tables[table_name]
        
        if table_name == 'actual_results':
            outcome_col = 'PlayResultSmoothed'
        else:  # discrete
            outcome_col = 'PitchCallSmoothed'
        
        # Create lookup dictionary for efficiency
        lookup_dict = {}
        for _, row in lookup_table.iterrows():
            key = (row['Count'], row[outcome_col])
            lookup_dict[key] = row['RunValue']
        
        # Vectorized lookup
        result = np.full(len(counts), np.nan)
        for i, (count, outcome) in enumerate(zip(counts, outcomes)):
            key = (count, outcome)
            if key in lookup_dict:
                result[i] = lookup_dict[key]
        
        return result
    
    def predict_total_bases_xrv(self, df, model_name, counts):
        """Predict total bases and convert to xRV using weighted probabilities."""
        if model_name == 'location_total_bases':
            # RandomForest model - needs dummy encoding
            features = self.prepare_features_for_rf(df)
        else:  # evla model
            # Assumes EVLA model uses ExitSpeed and Angle
            features = df[['ExitSpeed', 'Angle']].dropna()
        
        # Get probabilities for each total base outcome (0,1,2,3,4)
        probabilities = self.models[model_name].predict_proba(features)
        
        # Map total bases to PlayResult for lookup
        tb_to_result = {0: 'Out', 1: 'Single', 2: 'Double', 3: 'Triple', 4: 'HomeRun'}
        
        # Calculate weighted xRV for each prediction
        weighted_xrv = np.zeros(len(features))
        
        for tb in range(5):  # 0,1,2,3,4 total bases
            if tb < probabilities.shape[1]:  # Check if this outcome exists in predictions
                play_result = tb_to_result[tb]
                
                # Get xRV values for this outcome across all counts
                xrv_values = self.lookup_xrv_vectorized(
                    counts[:len(features)], 
                    [play_result] * len(features), 
                    'actual_results'
                )
                
                # Add weighted contribution
                weighted_xrv += probabilities[:, tb] * np.nan_to_num(xrv_values, 0)
        
        return weighted_xrv
    
    def calculate_process_plus(self, df):
        """Calculate Process+ components for the entire dataset."""
        print("🔄 Calculating Process+ components...")
        
        # Create a copy to avoid modifying original
        result_df = df.copy()
        
        # Create count column
        counts = self.create_count_column(df)
        result_df['Count'] = counts
        
        # Check which features are available
        available_features = [col for col in self.feature_cols if col in df.columns]
        missing_features = [col for col in self.feature_cols if col not in df.columns]
        
        if missing_features:
            print(f"❌ Missing required features in data: {missing_features}")
            print(f"✅ Available features: {len(available_features)}/{len(self.feature_cols)}")
            print("⚠️ Cannot proceed without all features for model consistency")
            return df  # Return original data without Process+ calculations
        
        # Filter to rows with ALL required features (no missing values allowed)
        feature_mask = df[self.feature_cols].notna().all(axis=1)
        valid_df = df[feature_mask].copy()
        valid_counts = counts[feature_mask]
        
        print(f"📊 Processing {len(valid_df)} pitches with complete feature data...")
        print(f"📊 Excluded {len(df) - len(valid_df)} pitches due to missing feature values")
        
        # 1. Baseline xRV (location model)
        print("📍 Calculating baseline xRV...")
        baseline_features = self.prepare_features_for_lgbm(valid_df)
        baseline_xrv = self.models['baseline'].predict(baseline_features)
        result_df.loc[feature_mask, 'baseline_xrv'] = baseline_xrv
        
        # 2. Swing/Take xRV based on actual action
        print("🎯 Calculating swing/take xRV...")
        swing_calls = ['StrikeSwinging', 'InPlay', 'FoulBallFieldable', 'FoulBallNotFieldable']
        take_calls = ['BallCalled', 'StrikeCalled', 'BallinDirt', 'BallIntentional', 'HitByPitch']
        
        swing_mask = valid_df['PitchCall'].isin(swing_calls)
        take_mask = valid_df['PitchCall'].isin(take_calls)
        
        # Predict swing xRV for swings
        if swing_mask.sum() > 0:
            swing_features = self.prepare_features_for_lgbm(valid_df[swing_mask])
            swing_xrv = self.models['swing'].predict(swing_features)
            result_df.loc[feature_mask & swing_mask, 'action_xrv'] = swing_xrv
        
        # Predict take xRV for takes
        if take_mask.sum() > 0:
            take_features = self.prepare_features_for_lgbm(valid_df[take_mask])
            take_xrv = self.models['take'].predict(take_features)
            result_df.loc[feature_mask & take_mask, 'action_xrv'] = take_xrv
        
        # 3. Total bases predictions for balls in play
        print("⚾ Calculating total bases predictions...")
        contact_mask = valid_df['PitchCall'] == 'InPlay'
        
        if contact_mask.sum() > 0:
            contact_df = valid_df[contact_mask]
            contact_counts = valid_counts[contact_mask]
            
            # Location-based total bases xRV
            location_tb_xrv = self.predict_total_bases_xrv(contact_df, 'location_total_bases', contact_counts)
            result_df.loc[feature_mask & contact_mask, 'location_total_bases_xrv'] = location_tb_xrv
            
            # EVLA-based total bases xRV (only for rows with ExitSpeed and Angle)
            evla_mask = contact_df[['ExitSpeed', 'Angle']].notna().all(axis=1)
            if evla_mask.sum() > 0:
                evla_df = contact_df[evla_mask]
                evla_counts = contact_counts[evla_mask]
                evla_tb_xrv = self.predict_total_bases_xrv(evla_df, 'evla_total_bases', evla_counts)
                
                # Map back to original dataframe
                evla_indices = result_df.index[feature_mask & contact_mask][evla_mask]
                result_df.loc[evla_indices, 'evla_total_bases_xrv'] = evla_tb_xrv
        
        # 4. Calculate Process+ components
        print("🧮 Calculating Process+ values...")
        
        # Decision Value = action_xrv - baseline_xrv
        result_df['decision_value'] = result_df['action_xrv'] - result_df['baseline_xrv']
        
        # Contact Value calculation
        result_df['contact_value'] = np.nan
        
        # For balls in play: location_total_bases_xrv - swing_xrv
        contact_value_mask = (result_df['PitchCall'] == 'InPlay') & result_df['location_total_bases_xrv'].notna()
        if contact_value_mask.sum() > 0:
            result_df.loc[contact_value_mask, 'contact_value'] = (
                result_df.loc[contact_value_mask, 'location_total_bases_xrv'] - 
                result_df.loc[contact_value_mask, 'action_xrv']
            )
        
        # For fouls and whiffs: lookup_xrv - swing_xrv
        foul_mask = result_df['PitchCall'].isin(['FoulBallFieldable', 'FoulBallNotFieldable'])
        whiff_mask = result_df['PitchCall'] == 'StrikeSwinging'
        
        for mask, pitch_call in [(foul_mask, 'FoulBall'), (whiff_mask, 'StrikeSwinging')]:
            if mask.sum() > 0:
                lookup_xrv = self.lookup_xrv_vectorized(
                    result_df.loc[mask, 'Count'],
                    [pitch_call] * mask.sum(),
                    'discrete'
                )
                result_df.loc[mask, 'contact_value'] = lookup_xrv - result_df.loc[mask, 'action_xrv']
        
        # Power Value = evla_total_bases_xrv - location_total_bases_xrv
        power_mask = result_df[['evla_total_bases_xrv', 'location_total_bases_xrv']].notna().all(axis=1)
        if power_mask.sum() > 0:
            result_df.loc[power_mask, 'power_value'] = (
                result_df.loc[power_mask, 'evla_total_bases_xrv'] - 
                result_df.loc[power_mask, 'location_total_bases_xrv']
            )
        
        # Process Value = sum of decision_value, contact_value, and power_value
        process_components = ['decision_value', 'contact_value', 'power_value']
        result_df['process_value'] = result_df[process_components].sum(axis=1, skipna=True)
        
        # Calculate Process+ scaled values
        if self.league_stats is not None:
            print("🎯 Calculating Process+ scaled values...")
            result_df = self.calculate_process_plus_scaling(result_df)
        else:
            print("⚠️ Skipping Process+ scaling - no league statistics available")
        
        print("✅ Process+ calculations complete!")
        return result_df
    
    def calculate_process_plus_scaling(self, df):
        """Calculate component-based Process+ scaled values using league statistics."""
        result_df = df.copy()
        
        # Component-based scaling: base 100 + deviations from league average
        components = {
            'decision': 'decision_value',
            'contact': 'contact_value', 
            'power': 'power_value'
        }
        
        for component_name, value_col in components.items():
            mean_key = f"{value_col}_mean"
            std_key = f"{value_col}_std"
            
            if mean_key in self.league_stats and std_key in self.league_stats:
                league_mean = self.league_stats[mean_key]
                league_std = self.league_stats[std_key]
                
                # Process+ formula: 100 + (value - league_mean) / league_std * 50
                plus_col = f"{component_name}_plus"
                result_df[plus_col] = 100 + (result_df[value_col] - league_mean) / league_std * 50
                
                print(f"  ✅ Calculated {plus_col} (mean={league_mean:.6f}, std={league_std:.6f})")
            else:
                print(f"  ⚠️ Missing league stats for {component_name}")
        
        # Calculate component-based Process+ (deviations stack additively)
        component_plus_cols = ['decision_plus', 'contact_plus', 'power_plus']
        available_plus_cols = [col for col in component_plus_cols if col in result_df.columns]
        
        if available_plus_cols:
            # Sum the deviations from 100, then add back the base 100
            deviations_sum = (result_df[available_plus_cols] - 100).sum(axis=1, skipna=True)
            result_df['process_plus_component'] = 100 + deviations_sum
            print(f"  ✅ Calculated process_plus_component (stacked deviations from components)")
        
        # Calculate overall Process+ for comparison (traditional method)
        if 'process_value_mean' in self.league_stats and 'process_value_std' in self.league_stats:
            process_mean = self.league_stats['process_value_mean']
            process_std = self.league_stats['process_value_std']
            
            result_df['process_plus_overall'] = 100 + (result_df['process_value'] - process_mean) / process_std * 50
            print(f"  ✅ Calculated process_plus_overall (mean={process_mean:.6f}, std={process_std:.6f})")
        
        return result_df
    
    def process_file(self, input_path):
        """Process a single CSV file and return the enhanced dataframe."""
        print(f"📂 Loading data from: {input_path}")
        
        # Load data
        df = pd.read_csv(input_path)
        print(f"📊 Loaded {len(df)} rows")
        
        # Calculate missing stuff features if needed
        df_with_features = self.calculate_missing_features(df)
        
        # Calculate Process+ metrics
        enhanced_df = self.calculate_process_plus(df_with_features)
        
        # Create output filename in application and leaderboards folder
        script_dir = os.path.dirname(os.path.abspath(__file__))  # Current script directory
        input_name = os.path.splitext(os.path.basename(input_path))[0]
        output_path = os.path.join(script_dir, f"{input_name}_with_process_plus.csv")
        
        # Save enhanced data
        enhanced_df.to_csv(output_path, index=False)
        print(f"💾 Saved enhanced data to: {output_path}")
        
        return enhanced_df, output_path

def main():
    """Main application with GUI file selection."""
    print("🎯 Process+ Metric Calculator")
    print("=" * 50)
    
    # Create calculator instance
    calculator = ProcessPlusCalculator()
    
    try:
        # Load models and lookup tables
        calculator.load_models_and_tables()
        
        # Create tkinter root window (hidden)
        root = tk.Tk()
        root.withdraw()
        
        # File selection dialog
        print("\n📁 Please select a CSV file to process...")
        file_path = filedialog.askopenfilename(
            title="Select CSV file to process",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")]
        )
        
        if not file_path:
            print("❌ No file selected. Exiting.")
            return
        
        # Process the file
        enhanced_df, output_path = calculator.process_file(file_path)
        
        # Show summary
        print("\n" + "=" * 50)
        print("🎉 PROCESSING COMPLETE!")
        print("=" * 50)
        print(f"📊 Processed pitches: {len(enhanced_df)}")
        print(f"📊 Pitches with decision values: {enhanced_df['decision_value'].notna().sum()}")
        print(f"📊 Pitches with contact values: {enhanced_df['contact_value'].notna().sum()}")
        print(f"📊 Pitches with power values: {enhanced_df['power_value'].notna().sum()}")
        print(f"💾 Output file: {output_path}")
        
        # Show success message
        messagebox.showinfo("Success", f"Process+ calculations complete!\n\nOutput saved to:\n{output_path}")
        
    except Exception as e:
        error_msg = f"❌ Error: {str(e)}"
        print(error_msg)
        messagebox.showerror("Error", error_msg)

if __name__ == "__main__":
    main()
