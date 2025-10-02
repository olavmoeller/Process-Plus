import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from tkinter import filedialog, Tk
import os
from datetime import datetime

# ==== PLAYER AND CONFIGURATION ====
PLAYER = "Trent Caraway"  # Change this to the desired player name (First Last format)
ROLLING_WINDOW = 200  # Number of pitches for rolling window

def convert_name_format(name):
    """Convert 'First Last' to 'Last, First' for CSV filtering and back for display."""
    if ',' in name:
        # Already in 'Last, First' format
        csv_name = name
        parts = name.split(', ')
        display_name = f"{parts[1]} {parts[0]}" if len(parts) == 2 else name
    else:
        # Convert 'First Last' to 'Last, First' for CSV
        parts = name.strip().split()
        if len(parts) >= 2:
            csv_name = f"{parts[-1]}, {' '.join(parts[:-1])}"
            display_name = name
        else:
            csv_name = name
            display_name = name
    
    return csv_name, display_name

print(f"📊 Rolling Process+ Plot Generator")
print(f"👤 Player: {PLAYER}")
print(f"📈 Rolling window: {ROLLING_WINDOW} pitches")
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

def load_and_filter_data(file_path, player_name):
    """Load CSV and filter for the specified player."""
    print(f"📂 Loading data from: {os.path.basename(file_path)}")
    
    try:
        # Convert name format for CSV filtering and display
        csv_name, display_name = convert_name_format(player_name)
        
        # Load the Process+ data
        df = pd.read_csv(file_path)
        print(f"📊 Loaded {len(df)} total rows")
        
        # Check for required columns
        required_columns = ['Batter', 'Date', 'decision_plus', 'contact_plus', 
                          'power_plus', 'process_plus_component']
        
        missing_columns = [col for col in required_columns if col not in df.columns]
        if missing_columns:
            print(f"❌ Missing required columns: {missing_columns}")
            print(f"✅ Available columns: {list(df.columns)}")
            return None
        
        # Filter by player using CSV format
        print(f"🔍 Filtering for player: {csv_name}")
        player_df = df[df['Batter'] == csv_name].copy()
        
        if len(player_df) == 0:
            print(f"❌ No data found for player: {csv_name}")
            print(f"📊 Available players: {sorted(df['Batter'].unique())}")
            return None
        
        print(f"📊 Found {len(player_df)} pitches for {display_name}")
        
        # Convert Date column to datetime
        player_df['Date'] = pd.to_datetime(player_df['Date'])
        
        # Sort by date
        player_df = player_df.sort_values('Date').reset_index(drop=True)
        
        # Extract year from the data
        year = player_df['Date'].dt.year.iloc[0]
        print(f"📅 Data year: {year}")
        
        return player_df, year, display_name
        
    except Exception as e:
        print(f"❌ Error loading data: {e}")
        return None

def calculate_rolling_values(df, window_size):
    """Calculate rolling averages for Process+ components, one point per day."""
    print(f"📈 Calculating rolling {window_size}-pitch averages...")
    
    if len(df) < window_size:
        print(f"❌ Player has only {len(df)} pitches, need at least {window_size}")
        return None
    
    # Check for required sorting columns
    required_sort_columns = ['Date', 'Inning', 'PAofInning', 'PitchofPA']
    missing_sort_columns = [col for col in required_sort_columns if col not in df.columns]
    
    if missing_sort_columns:
        print(f"⚠️ Missing sorting columns: {missing_sort_columns}")
        print("🔄 Using Date only for sorting...")
        df_sorted = df.sort_values(['Date']).reset_index(drop=True)
    else:
        print("✅ Sorting by Date, Inning, PAofInning, PitchofPA...")
        df_sorted = df.sort_values(['Date', 'Inning', 'PAofInning', 'PitchofPA']).reset_index(drop=True)
    
    # Get the last pitch of each day
    daily_last_pitches = df_sorted.groupby(df_sorted['Date'].dt.date).tail(1).index.tolist()
    
    # Calculate rolling averages only for last pitch of each day (after minimum window)
    rolling_data = []
    
    for idx in daily_last_pitches:
        if idx >= window_size - 1:  # Ensure we have enough prior pitches
            window_df = df_sorted.iloc[idx - window_size + 1:idx + 1]
            
            # Calculate averages for the window
            decision_avg = window_df['decision_plus'].mean()
            contact_avg = window_df['contact_plus'].mean()
            power_avg = window_df['power_plus'].mean()
            
            # Calculate component-based process+ (stacked deviations)
            process_component = 100 + (decision_avg - 100) + (contact_avg - 100) + (power_avg - 100)
            
            rolling_data.append({
                'Date': df_sorted.iloc[idx]['Date'],
                'decision_plus': decision_avg,
                'contact_plus': contact_avg,
                'power_plus': power_avg,
                'process_plus_component': process_component
            })
    
    rolling_df = pd.DataFrame(rolling_data)
    print(f"📊 Created {len(rolling_df)} rolling windows (one per day)")
    
    return rolling_df

def create_stacked_bar_chart(rolling_df, player_name, year, window_size):
    """Create the stacked bar chart with rolling Process+ values."""
    print("🎨 Creating stacked bar chart...")
    
    # Set up the plot style - square aspect ratio
    plt.style.use('dark_background')
    fig, ax = plt.subplots(figsize=(12, 12))  # Square aspect ratio
    fig.patch.set_facecolor('#1e3a5f')  # Dark blue background
    ax.set_facecolor('#1e3a5f')
    
    # Define colors
    decision_color = '#9932CC'  # Purple
    contact_color = '#FF8C00'   # Orange  
    power_color = '#32CD32'     # Green
    
    # Prepare data for stacking
    dates = rolling_df['Date']
    decision_values = rolling_df['decision_plus']
    contact_values = rolling_df['contact_plus']
    power_values = rolling_df['power_plus']
    process_values = rolling_df['process_plus_component']
    
    # Calculate proper stacking positions - separate positive and negative
    # Calculate bar width for better spacing between bars
    date_range = (dates.max() - dates.min()).days
    bar_width = max(0.4, date_range / len(dates) * 0.3)  # Narrower bars with more spacing
    
    # Calculate deviations from 100
    decision_deviation = decision_values - 100
    contact_deviation = contact_values - 100
    power_deviation = power_values - 100
    
    # Initialize tracking for positive and negative stacks
    positive_top = np.full(len(dates), 100.0)  # Track top of positive stack
    negative_bottom = np.full(len(dates), 100.0)  # Track bottom of negative stack
    
    # Process each component
    components = [
        ('decision', decision_deviation),
        ('contact', contact_deviation), 
        ('power', power_deviation)
    ]
    
    bars_data = []
    
    for name, deviation in components:
        for i in range(len(dates)):
            if deviation[i] > 0:
                # Positive: stack upward from current positive top
                bottom = positive_top[i]
                height = deviation[i]
                positive_top[i] += deviation[i]
            elif deviation[i] < 0:
                # Negative: stack downward from current negative bottom
                bottom = negative_bottom[i] + deviation[i]
                height = abs(deviation[i])
                negative_bottom[i] += deviation[i]
            else:
                # Zero deviation: no bar
                bottom = 100
                height = 0
            
            bars_data.append({
                'component': name,
                'date_idx': i,
                'bottom': bottom,
                'height': height
            })
    
    # Separate bars by component for plotting
    decision_bottoms = np.full(len(dates), 100.0)
    decision_heights = np.zeros(len(dates))
    contact_bottoms = np.full(len(dates), 100.0)
    contact_heights = np.zeros(len(dates))
    power_bottoms = np.full(len(dates), 100.0)
    power_heights = np.zeros(len(dates))
    
    for bar in bars_data:
        idx = bar['date_idx']
        if bar['component'] == 'decision':
            decision_bottoms[idx] = bar['bottom']
            decision_heights[idx] = bar['height']
        elif bar['component'] == 'contact':
            contact_bottoms[idx] = bar['bottom']
            contact_heights[idx] = bar['height']
        elif bar['component'] == 'power':
            power_bottoms[idx] = bar['bottom']
            power_heights[idx] = bar['height']
    
    # Plot the bars using the calculated positions with black outlines
    ax.bar(dates, decision_heights, bottom=decision_bottoms, 
           color=decision_color, alpha=0.9, width=bar_width, 
           edgecolor='black', linewidth=1.5, label='Decision')
    
    ax.bar(dates, contact_heights, bottom=contact_bottoms, 
           color=contact_color, alpha=0.9, width=bar_width,
           edgecolor='black', linewidth=1.5, label='Contact')
    
    ax.bar(dates, power_heights, bottom=power_bottoms, 
           color=power_color, alpha=0.9, width=bar_width,
           edgecolor='black', linewidth=1.5, label='Power')
    
    # Add the horizontal line at 100
    ax.axhline(y=100, color='white', linestyle='-', linewidth=2, alpha=0.8)
    
    # Add the trend line for overall process+
    ax.plot(dates, process_values, color='white', linewidth=3, alpha=0.9, label='Process+')
    
    # Customize the plot
    # Set limits and y-axis ticks with padding for bars
    ax.set_ylim(50, 175)
    
    # Add padding to x-axis so bars aren't cut off
    date_range = (dates.max() - dates.min()).days
    padding = max(1, date_range * 0.02)  # 2% padding or minimum 1 day
    ax.set_xlim(dates.min() - pd.Timedelta(days=padding), 
                dates.max() + pd.Timedelta(days=padding))
    
    # Set y-axis ticks every 25 points
    ax.set_yticks(range(50, 176, 25))  # 50, 75, 100, 125, 150, 175
    
    # Remove borders
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['bottom'].set_visible(False)
    ax.spines['left'].set_visible(False)
    
    # Set title and subtitle with even larger fonts for readability
    plt.suptitle(f"{player_name}'s {year} Process+", 
                fontsize=28, fontweight='bold', color='white', y=0.96)
    
    # Add subtitle above the plot area
    fig.text(0.5, 0.92, f"Rolling {window_size} pitches faced", 
             ha='center', va='top', fontsize=20, color='white', alpha=0.8)
    
    # Create horizontal legend below subtitle with larger font
    legend_elements = [
        mpatches.Patch(color=decision_color, label='Decisions'),
        mpatches.Patch(color=contact_color, label='Contact'),
        mpatches.Patch(color=power_color, label='Power'),
        plt.Line2D([0], [0], color='white', linewidth=3, label='Process+')
    ]
    
    legend = fig.legend(handles=legend_elements, loc='upper center', 
                       bbox_to_anchor=(0.5, 0.87), ncol=4,
                       frameon=False, fontsize=16, labelcolor='white')
    
    # Add footer with last date - move it below x-axis
    last_date = dates.max().strftime('%B %d, %Y')
    fig.text(0.5, 0.05, f"Through {last_date}", 
             ha='center', va='bottom', fontsize=14, color='white', alpha=0.7)
    
    # Format dates on x-axis - horizontal alignment and much larger font
    ax.tick_params(axis='x', colors='white', rotation=0, labelsize=20)
    ax.tick_params(axis='y', colors='white', labelsize=20)
    
    # Format x-axis dates to show M/D format (no leading zeros)
    import matplotlib.dates as mdates
    from matplotlib.ticker import FuncFormatter
    
    def date_formatter(x, pos):
        """Custom date formatter to remove leading zeros on Windows."""
        date = mdates.num2date(x)
        return f"{date.month}/{date.day}"
    
    ax.xaxis.set_major_formatter(FuncFormatter(date_formatter))
    
    # Set y-axis label with larger font
    ax.set_ylabel('Process+ Value', fontsize=16, color='white')
    
    # Adjust layout to accommodate title, subtitle, legend, and footer
    plt.subplots_adjust(top=0.82, bottom=0.12, left=0.1, right=0.95)
    
    # Save the plot with rolling window in filename to output subfolder
    script_dir = os.path.dirname(os.path.abspath(__file__))
    output_dir = os.path.join(script_dir, "output")
    
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    safe_player_name = player_name.replace(', ', '_').replace(' ', '_')
    output_path = os.path.join(output_dir, f"{safe_player_name}_{year}_rolling_{window_size}_process_plus.png")
    
    plt.savefig(output_path, dpi=300, bbox_inches='tight', 
                facecolor='#1e3a5f', edgecolor='none')
    
    print(f"💾 Plot saved to: {os.path.basename(output_path)}")
    
    # Show the plot
    plt.show()
    
    return output_path

def main():
    """Main execution function."""
    # Select the Process+ file
    file_path = select_process_plus_file()
    if not file_path:
        return
    
    # Load and filter data
    result = load_and_filter_data(file_path, PLAYER)
    if result is None:
        return
    
    player_df, year, display_name = result
    
    # Calculate rolling values
    rolling_df = calculate_rolling_values(player_df, ROLLING_WINDOW)
    if rolling_df is None:
        return
    
    # Create the plot using display name
    output_path = create_stacked_bar_chart(rolling_df, display_name, year, ROLLING_WINDOW)
    if output_path is None:
        return
    
    print("\n" + "=" * 50)
    print("🎉 ROLLING PLOT GENERATION COMPLETE!")
    print("=" * 50)
    print(f"👤 Player: {display_name}")
    print(f"📅 Year: {year}")
    print(f"📈 Rolling windows: {len(rolling_df)}")
    print(f"📊 Date range: {rolling_df['Date'].min().strftime('%m/%d')} - {rolling_df['Date'].max().strftime('%m/%d')}")
    print(f"💾 Output: {os.path.basename(output_path)}")

if __name__ == "__main__":
    main()
