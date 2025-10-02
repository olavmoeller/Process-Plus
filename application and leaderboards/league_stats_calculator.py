import pandas as pd
import numpy as np
import joblib
import json
import os
from tkinter import filedialog, Tk
import sys

# Add parent directory to path to import ProcessPlusCalculator
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

class LeagueStatsCalculator:
    """Calculate league-wide statistics for Process+ normalization."""
    
    def __init__(self):
        print("🏟️ League Statistics Calculator")
        print("=" * 50)
        
    def select_league_file(self):
        """Select the league CSV file using tkinter."""
        root = Tk()
        root.withdraw()
        
        print("📁 Please select the league CSV file...")
        file_path = filedialog.askopenfilename(
            title="Select League CSV File",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")]
        )
        
        root.destroy()
        
        if not file_path:
            print("❌ No file selected. Exiting.")
            return None
        
        return file_path
    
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
    
    def calculate_league_process_values(self, df):
        """Apply Process+ models to calculate league-wide values (copied from ProcessPlusCalculator)."""
        print("🔄 Calculating Process+ values for league data...")
        
        # Load models and data (copied from ProcessPlusCalculator)
        models_dir = "models"
        
        # Load models
        models = {}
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
                models[name] = joblib.load(path)
                print(f"✅ Loaded {name} model")
            else:
                raise FileNotFoundError(f"❌ Model not found: {path}")
        
        # Load lookup tables
        lookup_tables = {}
        lookup_files = {
            'actual_results': 'xrv_actual_results_lookup_table_corrected.csv',
            'discrete': 'xrv_discrete_lookup_table_corrected.csv'
        }
        
        for name, filename in lookup_files.items():
            path = os.path.join(models_dir, filename)
            if os.path.exists(path):
                lookup_tables[name] = pd.read_csv(path)
                print(f"✅ Loaded {name} lookup table")
            else:
                raise FileNotFoundError(f"❌ Lookup table not found: {path}")
        
        # Load categorical features
        categories = {}
        categories_path = os.path.join(models_dir, 'decision_models_categories.json')
        if os.path.exists(categories_path):
            try:
                with open(categories_path, 'r') as f:
                    categories = json.load(f)
                print("✅ Loaded categorical feature mappings")
            except Exception as e:
                print(f"⚠️ Error loading categories: {e}")
                categories = {}
        else:
            print("⚠️ Categories file not found - using default categorical handling")
            categories = {}
        
        # Pre-create lookup dictionaries for performance
        self.lookup_dicts = {
            'actual_results': dict(zip(zip(lookup_tables['actual_results']['Count'], 
                                         lookup_tables['actual_results']['PlayResultSmoothed']), 
                                     lookup_tables['actual_results']['RunValue'])),
            'discrete': dict(zip(zip(lookup_tables['discrete']['Count'], 
                                   lookup_tables['discrete']['PitchCallSmoothed']), 
                               lookup_tables['discrete']['RunValue']))
        }
        
        # Feature columns
        feature_cols = [
            'RelSpeed', 'SpinRate', 'SpinAxis', 'Extension', 'a_horz', 'a_vert', 
            'RelHeight', 'RelSide', 'SpeedDiff', 'HBreakDiff', 'VBreakDiff',
            'PlateLocHeight', 'PlateLocSide', 'Balls', 'Strikes',
            'AutoPitchType', 'PitcherThrows', 'BatterSide'
        ]
        
        # Calculate Process+ components (simplified version)
        result_df = self.calculate_process_plus_components(df, models, lookup_tables, categories, feature_cols)
        
        return result_df
    
    def calculate_process_plus_components(self, df, models, lookup_tables, categories, feature_cols):
        """Calculate Process+ components (copied and simplified from ProcessPlusCalculator)."""
        print("🔄 Calculating Process+ components...")
        
        # Check for required features
        missing_features = [col for col in feature_cols if col not in df.columns]
        available_features = [col for col in feature_cols if col in df.columns]
        
        if missing_features:
            print(f"❌ Missing required features in data: {missing_features}")
            print(f"✅ Available features: {len(available_features)}/{len(feature_cols)}")
            print("⚠️ Cannot proceed without all features for model consistency")
            return df  # Return original data without Process+ calculations
        
        # Filter to only pitches with complete feature data
        feature_mask = df[feature_cols].notna().all(axis=1)
        valid_df = df[feature_mask].copy()
        
        print(f"📊 Processing {len(valid_df)} pitches with complete feature data...")
        print(f"📊 Excluded {len(df) - len(valid_df)} pitches due to missing feature values")
        
        if len(valid_df) == 0:
            print("❌ No valid pitches to process")
            return df
        
        # Create count column for lookup tables
        counts = 'C_' + valid_df['Balls'].astype(str) + '-' + valid_df['Strikes'].astype(str)
        
        # Prepare result dataframe
        result_df = df.copy()
        
        # Prepare features for LightGBM models
        lgbm_features = self.prepare_features_for_lgbm(valid_df, categories, feature_cols)
        
        # Calculate baseline xRV
        print("📍 Calculating baseline xRV...")
        baseline_xrv = models['baseline'].predict(lgbm_features)
        result_df.loc[feature_mask, 'baseline_xrv'] = baseline_xrv
        
        # Calculate swing/take xRV
        print("🎯 Calculating swing/take xRV...")
        swing_xrv = models['swing'].predict(lgbm_features)
        take_xrv = models['take'].predict(lgbm_features)
        result_df.loc[feature_mask, 'swing_xrv'] = swing_xrv
        result_df.loc[feature_mask, 'take_xrv'] = take_xrv
        
        # Calculate total bases predictions
        print("⚾ Calculating total bases predictions...")
        rf_features = self.prepare_features_for_rf(valid_df, feature_cols)
        
        # Location-based total bases prediction (for contact value)
        location_probs = models['location_total_bases'].predict_proba(rf_features)
        location_tb_xrv = self.convert_total_bases_probs_to_xrv(location_probs, counts, lookup_tables)
        result_df.loc[feature_mask, 'location_total_bases_xrv'] = location_tb_xrv
        
        # EVLA-based total bases prediction (for power value) - only for balls in play
        contact_mask = valid_df['PitchCall'] == 'InPlay'
        if contact_mask.sum() > 0:
            contact_df = valid_df[contact_mask]
            contact_counts = counts[contact_mask]
            
            if all(col in contact_df.columns for col in ['ExitSpeed', 'Angle']):
                evla_features = contact_df[['ExitSpeed', 'Angle']].dropna()
                valid_evla_mask = contact_df[['ExitSpeed', 'Angle']].notna().all(axis=1)
                
                if len(evla_features) > 0:
                    evla_probs = models['evla_total_bases'].predict_proba(evla_features)
                    evla_tb_xrv = self.convert_total_bases_probs_to_xrv(evla_probs, contact_counts[valid_evla_mask], lookup_tables)
                    
                    # Map back to original dataframe
                    contact_indices = valid_df.index[contact_mask][valid_evla_mask]
                    result_df.loc[contact_indices, 'evla_total_bases_xrv'] = evla_tb_xrv
        
        # Calculate decision values
        print("🧠 Calculating decision values...")
        swing_mask = valid_df['PitchCall'].isin(['StrikeSwinging', 'InPlay', 'FoulBallFieldable', 'FoulBallNotFieldable'])
        take_mask = ~swing_mask & feature_mask
        
        # Decision Value = actual_action_xrv - baseline_xrv
        result_df.loc[feature_mask & swing_mask, 'decision_value'] = (
            result_df.loc[feature_mask & swing_mask, 'swing_xrv'] - 
            result_df.loc[feature_mask & swing_mask, 'baseline_xrv']
        )
        result_df.loc[feature_mask & take_mask, 'decision_value'] = (
            result_df.loc[feature_mask & take_mask, 'take_xrv'] - 
            result_df.loc[feature_mask & take_mask, 'baseline_xrv']
        )
        
        # Calculate contact values
        print("🎯 Calculating contact values...")
        # For balls in play: location_total_bases_xrv - swing_xrv
        contact_value_mask = (result_df['PitchCall'] == 'InPlay') & result_df['location_total_bases_xrv'].notna()
        if contact_value_mask.sum() > 0:
            result_df.loc[contact_value_mask, 'contact_value'] = (
                result_df.loc[contact_value_mask, 'location_total_bases_xrv'] - 
                result_df.loc[contact_value_mask, 'swing_xrv']
            )
        
        # For whiffs and fouls: lookup_xrv - swing_xrv
        whiff_foul_mask = result_df['PitchCall'].isin(['StrikeSwinging', 'FoulBallFieldable', 'FoulBallNotFieldable'])
        # Only apply to pitches with valid features
        whiff_foul_valid_mask = whiff_foul_mask & feature_mask
        
        if whiff_foul_valid_mask.sum() > 0:
            # Map foul ball types to the smoothed version for lookup
            smoothed_outcomes = result_df.loc[whiff_foul_valid_mask, 'PitchCall'].copy()
            smoothed_outcomes = smoothed_outcomes.replace({
                'FoulBallFieldable': 'FoulBall',
                'FoulBallNotFieldable': 'FoulBall'
            })
            
            # Use the valid subset of counts that aligns with whiff_foul_valid_mask
            valid_whiff_foul_mask = whiff_foul_mask[feature_mask]
            whiff_foul_xrv = self.lookup_xrv_vectorized(
                counts[valid_whiff_foul_mask], 
                smoothed_outcomes, 
                lookup_tables, 'discrete'
            )
            result_df.loc[whiff_foul_valid_mask, 'contact_value'] = (
                whiff_foul_xrv - result_df.loc[whiff_foul_valid_mask, 'swing_xrv']
            )
        
        # Calculate power values
        print("💪 Calculating power values...")
        # Power Value = evla_total_bases_xrv - location_total_bases_xrv
        power_mask = result_df[['evla_total_bases_xrv', 'location_total_bases_xrv']].notna().all(axis=1)
        if power_mask.sum() > 0:
            result_df.loc[power_mask, 'power_value'] = (
                result_df.loc[power_mask, 'evla_total_bases_xrv'] - 
                result_df.loc[power_mask, 'location_total_bases_xrv']
            )
        
        # Calculate process value (sum of components)
        process_components = ['decision_value', 'contact_value', 'power_value']
        result_df['process_value'] = result_df[process_components].sum(axis=1, skipna=True)
        
        # Create count column for easy reference
        result_df['C_count'] = 'C_' + result_df['Balls'].astype(str) + '-' + result_df['Strikes'].astype(str)
        
        print("✅ Process+ calculations complete!")
        return result_df
    
    def apply_process_plus_scaling(self, df, league_stats):
        """Apply Process+ scaling using the calculated league statistics."""
        print("🎯 Applying Process+ scaling...")
        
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
            
            if mean_key in league_stats and std_key in league_stats:
                league_mean = league_stats[mean_key]
                league_std = league_stats[std_key]
                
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
        if 'process_value_mean' in league_stats and 'process_value_std' in league_stats:
            process_mean = league_stats['process_value_mean']
            process_std = league_stats['process_value_std']
            
            result_df['process_plus_overall'] = 100 + (result_df['process_value'] - process_mean) / process_std * 50
            print(f"  ✅ Calculated process_plus_overall (mean={process_mean:.6f}, std={process_std:.6f})")
        
        return result_df
    
    def prepare_features_for_lgbm(self, df, categories, feature_cols):
        """Prepare features for LightGBM models."""
        df_prepared = df.copy()
        
        # Set categorical columns to 'category' dtype for LightGBM
        categorical_features = ['AutoPitchType', 'PitcherThrows', 'BatterSide']
        for col in categorical_features:
            if col in df_prepared.columns:
                df_prepared[col] = df_prepared[col].astype('category')
                # Set categories to match training data
                if col in categories:
                    df_prepared[col] = df_prepared[col].cat.set_categories(categories[col])
        
        return df_prepared[feature_cols]
    
    def prepare_features_for_rf(self, df, feature_cols):
        """Prepare features for RandomForest models in the exact order expected by the trained model."""
        df_prepared = df.copy()
        
        # Convert categorical columns to dummy variables
        categorical_features = ['AutoPitchType', 'PitcherThrows', 'BatterSide']
        df_prepared = pd.get_dummies(df_prepared, columns=categorical_features, drop_first=True)
        
        # Exact feature order expected by the trained model
        expected_feature_order = [
            'RelSpeed', 'SpinRate', 'SpinAxis', 'Extension', 'a_horz', 'a_vert', 
            'RelHeight', 'RelSide', 'SpeedDiff', 'HBreakDiff', 'VBreakDiff',
            'PlateLocHeight', 'PlateLocSide', 'Balls', 'Strikes',
            'AutoPitchType_Curveball', 'AutoPitchType_Cutter', 'AutoPitchType_Four-Seam', 
            'AutoPitchType_Other', 'AutoPitchType_Sinker', 'AutoPitchType_Slider', 'AutoPitchType_Splitter',
            'PitcherThrows_Left', 'PitcherThrows_Right', 
            'BatterSide_RIght', 'BatterSide_Right', 'BatterSide_Undefined'
        ]
        
        # Create missing dummy columns with 0 values
        for feature_name in expected_feature_order:
            if feature_name not in df_prepared.columns:
                df_prepared[feature_name] = 0
        
        # Return features in the exact expected order
        return df_prepared[expected_feature_order]
    
    def convert_total_bases_probs_to_xrv(self, probs, counts, lookup_tables):
        """Convert total bases probabilities to xRV using vectorized weighted average."""
        total_bases_mapping = {0: 'Out', 1: 'Single', 2: 'Double', 3: 'Triple', 4: 'HomeRun'}
        
        # Use pre-created lookup dictionary for fast access
        lookup_dict = self.lookup_dicts['actual_results']
        
        # Vectorized approach: create xRV matrix for all count-outcome combinations
        num_pitches = len(counts)
        num_classes = len(total_bases_mapping)
        
        # Create xRV values for each total bases class for each pitch
        xrv_matrix = np.zeros((num_pitches, num_classes))
        
        for tb_class, play_result in total_bases_mapping.items():
            # Vectorized lookup for this outcome across all counts
            xrv_values = np.array([lookup_dict.get((count, play_result), 0) for count in counts])
            xrv_matrix[:, tb_class] = xrv_values
        
        # Vectorized weighted average: element-wise multiply and sum
        weighted_xrv = np.sum(probs * xrv_matrix, axis=1)
        
        return weighted_xrv
    
    def lookup_xrv_vectorized(self, counts, outcomes, lookup_tables, table_name):
        """Vectorized lookup of xRV values."""
        # Use pre-created lookup dictionary for fast access
        lookup_dict = self.lookup_dicts[table_name]
        
        # Create lookup keys and vectorized lookup
        lookup_keys = list(zip(counts, outcomes))
        return np.array([lookup_dict.get(key, 0) for key in lookup_keys])
    
    def lookup_single_xrv(self, count, outcome, lookup_tables, table_name):
        """Lookup single xRV value."""
        lookup_table = lookup_tables[table_name]
        
        if table_name == 'actual_results':
            match = lookup_table[(lookup_table['Count'] == count) & 
                               (lookup_table['PlayResultSmoothed'] == outcome)]
        else:  # discrete
            match = lookup_table[(lookup_table['Count'] == count) & 
                               (lookup_table['PitchCallSmoothed'] == outcome)]
        
        return match['RunValue'].iloc[0] if len(match) > 0 else 0
    
    def calculate_league_statistics(self, df):
        """Calculate mean and standard deviation for each Process+ component."""
        print("📊 Calculating league statistics...")
        
        # Define the components we want statistics for
        components = ['decision_value', 'contact_value', 'power_value', 'process_value']
        
        league_stats = {}
        
        for component in components:
            if component in df.columns:
                # Remove NaN values for calculation
                values = df[component].dropna()
                
                if len(values) > 0:
                    league_stats[f"{component}_mean"] = float(values.mean())
                    league_stats[f"{component}_std"] = float(values.std())
                    league_stats[f"{component}_count"] = int(len(values))
                    
                    print(f"  ✅ {component}: mean={league_stats[f'{component}_mean']:.6f}, std={league_stats[f'{component}_std']:.6f}, n={league_stats[f'{component}_count']}")
                else:
                    print(f"  ⚠️ {component}: No valid values found")
            else:
                print(f"  ❌ {component}: Column not found in data")
        
        return league_stats
    
    def save_league_statistics(self, stats, output_path=None):
        """Save league statistics to JSON file."""
        if output_path is None:
            script_dir = os.path.dirname(os.path.abspath(__file__))
            output_path = os.path.join(script_dir, "league_process_plus_stats.json")
        
        with open(output_path, 'w') as f:
            json.dump(stats, f, indent=2)
        
        print(f"💾 League statistics saved to: {output_path}")
        return output_path
    
    def save_league_data(self, df_with_process, original_path):
        """Save the full league dataset with Process+ values."""
        # Create output filename
        original_name = os.path.splitext(os.path.basename(original_path))[0]
        script_dir = os.path.dirname(os.path.abspath(__file__))
        output_path = os.path.join(script_dir, f"{original_name}_with_process_plus.csv")
        
        try:
            df_with_process.to_csv(output_path, index=False)
            print(f"💾 League dataset with Process+ saved to: {os.path.basename(output_path)}")
            
            # Show summary of Process+ columns added
            process_columns = [col for col in df_with_process.columns if 'process' in col.lower() or col.endswith('_plus') or col.endswith('_value')]
            print(f"📊 Added columns: {', '.join(process_columns)}")
            
            return output_path
            
        except Exception as e:
            print(f"❌ Error saving league dataset: {e}")
            return None
    
    def run(self):
        """Main execution function."""
        # Select league file
        file_path = self.select_league_file()
        if not file_path:
            return
        
        print(f"📂 Loading league data from: {file_path}")
        
        try:
            # Load data
            df = pd.read_csv(file_path)
            print(f"📊 Loaded {len(df)} rows")
            
            # Calculate missing features
            df_with_features = self.calculate_missing_features(df)
            
            # Calculate Process+ values
            df_with_process = self.calculate_league_process_values(df_with_features)
            
            # Calculate league statistics
            league_stats = self.calculate_league_statistics(df_with_process)
            
            # Apply Process+ scaling using the calculated league statistics
            df_with_process_plus = self.apply_process_plus_scaling(df_with_process, league_stats)
            
            # Save statistics
            stats_output_path = self.save_league_statistics(league_stats)
            
            # Save the full dataset with Process+ values
            data_output_path = self.save_league_data(df_with_process_plus, file_path)
            
            print("\n" + "=" * 50)
            print("🎉 LEAGUE STATISTICS CALCULATION COMPLETE!")
            print("=" * 50)
            print(f"📊 Processed {len(df)} pitches")
            print(f"💾 Statistics saved to: {os.path.basename(stats_output_path)}")
            print(f"💾 Full dataset saved to: {os.path.basename(data_output_path)}")
            
        except Exception as e:
            print(f"❌ Error processing league data: {e}")
            import traceback
            traceback.print_exc()

if __name__ == "__main__":
    calculator = LeagueStatsCalculator()
    calculator.run()
