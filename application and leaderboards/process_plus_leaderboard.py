import pandas as pd
import numpy as np
from tkinter import filedialog, Tk
import os

# ==== TEAM FILTER CONFIGURATION ====
# Change this value to filter by different teams, or set to None for league-wide
TEAM_FILTER = None  # Set to None for league-wide, or "TEAM_NAME" for specific team

# ==== MINIMUM PITCH COUNT FILTER ====
# Minimum number of pitches faced to be included in leaderboard
MIN_PITCH_COUNT = 0

print(f"🏆 Process+ Leaderboard Generator")
print(f"📊 Filtering for team: {'League-wide' if TEAM_FILTER is None else TEAM_FILTER}")
print(f"📊 Minimum pitch count: {MIN_PITCH_COUNT}")
print("=" * 50)

def select_process_plus_file():
    """Select the Process+ CSV file using tkinter."""
    root = Tk()
    root.withdraw()
    
    print("📁 Please select the Process+ CSV file...")
    file_path = filedialog.askopenfilename(
        title="Select Process+ CSV File",
        filetypes=[("CSV files", "*.csv"), ("All files", "*.*")]
    )
    
    root.destroy()
    
    if not file_path:
        print("❌ No file selected. Exiting.")
        return None
    
    return file_path

def create_leaderboard(file_path, team_filter):
    """Create Process+ leaderboard from the input CSV."""
    print(f"📂 Loading data from: {os.path.basename(file_path)}")
    
    try:
        # Load the Process+ data
        df = pd.read_csv(file_path)
        print(f"📊 Loaded {len(df)} rows")
        
        # Check for required columns
        required_columns = ['BatterTeam', 'Batter', 'decision_plus', 'contact_plus', 
                          'power_plus', 'process_plus_overall', 'process_plus_component']
        
        missing_columns = [col for col in required_columns if col not in df.columns]
        if missing_columns:
            print(f"❌ Missing required columns: {missing_columns}")
            print(f"✅ Available columns: {list(df.columns)}")
            return None
        
        # Filter by team (if specified)
        if team_filter is not None:
            print(f"🔍 Filtering for team: {team_filter}")
            team_df = df[df['BatterTeam'] == team_filter].copy()
            
            if len(team_df) == 0:
                print(f"❌ No data found for team: {team_filter}")
                print(f"📊 Available teams: {sorted(df['BatterTeam'].unique())}")
                return None
            
            print(f"📊 Found {len(team_df)} pitches for {team_filter}")
        else:
            print("🔍 Processing league-wide data (no team filter)")
            team_df = df.copy()
            print(f"📊 Found {len(team_df)} total pitches across all teams")
        
        # Group by Batter and calculate averages
        print("📊 Creating leaderboard...")
        
        leaderboard = team_df.groupby('Batter').agg({
            'decision_plus': 'mean',
            'contact_plus': 'mean', 
            'power_plus': 'mean',
            'process_plus_overall': 'mean',
            'process_plus_component': 'mean'
        }).reset_index()
        
        # Add pitch count as a separate calculation
        pitch_counts = team_df.groupby('Batter').size().reset_index(name='PitchCount')
        leaderboard = leaderboard.merge(pitch_counts, on='Batter')
        
        # Rename columns for clarity
        leaderboard.columns = ['Batter', 'DecisionPlus', 'ContactPlus', 
                              'PowerPlus', 'ProcessPlusOverall', 'ProcessPlusComponent', 'PitchCount']
        
        # Calculate the correct component-based Process+ from the averaged components
        # Component Process+ = 100 + sum of deviations from 100
        leaderboard['ProcessPlusComponent'] = (
            100 + 
            (leaderboard['DecisionPlus'] - 100) + 
            (leaderboard['ContactPlus'] - 100) + 
            (leaderboard['PowerPlus'] - 100)
        )
        
        # Reorder columns to have PitchCount after Batter
        leaderboard = leaderboard[['Batter', 'PitchCount', 'DecisionPlus', 'ContactPlus', 
                                  'PowerPlus', 'ProcessPlusOverall', 'ProcessPlusComponent']]
        
        # Filter by minimum pitch count for reliable sample size
        leaderboard = leaderboard[leaderboard['PitchCount'] >= MIN_PITCH_COUNT].copy()
        print(f"📊 Filtered to {len(leaderboard)} batters with at least {MIN_PITCH_COUNT} pitches")
        
        # Sort by Process+ Component (descending - higher is better)
        leaderboard = leaderboard.sort_values('ProcessPlusComponent', ascending=False).reset_index(drop=True)
        
        # Round values for readability
        numeric_columns = ['DecisionPlus', 'ContactPlus', 'PowerPlus', 'ProcessPlusOverall', 'ProcessPlusComponent']
        leaderboard[numeric_columns] = leaderboard[numeric_columns].round(1)
        
        print(f"✅ Created leaderboard with {len(leaderboard)} batters")
        
        return leaderboard
        
    except Exception as e:
        print(f"❌ Error processing data: {e}")
        return None

def save_leaderboard(leaderboard, original_path):
    """Save the leaderboard to a new CSV file."""
    # Create output filename
    original_name = os.path.splitext(os.path.basename(original_path))[0]
    script_dir = os.path.dirname(os.path.abspath(__file__))
    output_path = os.path.join(script_dir, f"{original_name}_leaderboard.csv")
    
    try:
        leaderboard.to_csv(output_path, index=False)
        print(f"💾 Leaderboard saved to: {os.path.basename(output_path)}")
        
        # Display top 10 for preview
        print("\n🏆 TOP 10 LEADERBOARD PREVIEW:")
        print("=" * 80)
        print(leaderboard.head(10).to_string(index=False))
        
        return output_path
        
    except Exception as e:
        print(f"❌ Error saving leaderboard: {e}")
        return None

def main():
    """Main execution function."""
    # Select the Process+ file
    file_path = select_process_plus_file()
    if not file_path:
        return
    
    # Create the leaderboard
    leaderboard = create_leaderboard(file_path, TEAM_FILTER)
    if leaderboard is None:
        return
    
    # Save the leaderboard
    output_path = save_leaderboard(leaderboard, file_path)
    if output_path is None:
        return
    
    print("\n" + "=" * 50)
    print("🎉 LEADERBOARD GENERATION COMPLETE!")
    print("=" * 50)
    print(f"📊 Team: {'League-wide' if TEAM_FILTER is None else TEAM_FILTER}")
    print(f"📁 Input: {os.path.basename(file_path)}")
    print(f"💾 Output: {os.path.basename(output_path)}")
    print(f"👥 Batters: {len(leaderboard)}")
    print(f"🏆 Leader: {leaderboard.iloc[0]['Batter']} ({leaderboard.iloc[0]['ProcessPlusComponent']:.1f})")

if __name__ == "__main__":
    main()
