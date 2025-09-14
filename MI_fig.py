import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from pathlib import Path
import json
import matplotlib.gridspec as gridspec
import ast
from collections import Counter
from matplotlib.image import imread

# Set up directories
DATA_DIRS = {
    "sonata": "sonata_csvs",
    "quartet": "quartet_csvs"
}
PANEL_DIR = "panels"
AXIS_INFO_DIR = "axis_info"
Path(PANEL_DIR).mkdir(exist_ok=True)
Path(AXIS_INFO_DIR).mkdir(exist_ok=True)

# Configure style with updated font sizes
plt.rcParams.update({
    "text.usetex": False,  # Disabled to avoid rendering issues
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica"],
})
sns.set(style="white", font="Helvetica")

# Define consistent color palette
composer_colors = {
    "schubert": "#ff7f0e",
    "beethoven": "#2ca02c",
    "haydn": "#1f77b4",
    "mozart": "#d62728"
}

# Helper function to safely convert string to list
def safe_convert_to_list(x):
    try:
        if isinstance(x, str):
            return ast.literal_eval(x)  # Safer than eval
        return x
    except:
        return None

def calculate_mutual_information(sequence, tau):
    """Calculate mutual information between notes separated by lag tau"""
    if tau >= len(sequence):
        return 0.0

    # Create pairs of (current_note, future_note) separated by tau
    pairs = [(sequence[i], sequence[i + tau]) for i in range(len(sequence) - tau)]

    if not pairs:
        return 0.0

    # Count joint occurrences
    joint_counts = Counter(pairs)
    n_pairs = len(pairs)

    # Count marginal occurrences
    current_counts = Counter([pair[0] for pair in pairs])
    future_counts = Counter([pair[1] for pair in pairs])

    # Calculate mutual information
    mi = 0.0
    for (x, y), joint_count in joint_counts.items():
        p_xy = joint_count / n_pairs
        p_x = current_counts[x] / n_pairs
        p_y = future_counts[y] / n_pairs

        if p_xy > 0 and p_x > 0 and p_y > 0:
            mi += p_xy * np.log2(p_xy / (p_x * p_y))

    return mi

def generate_triplet_pattern(length=200):
    """Generate the triplet pattern: CDCBCBABAGAGFGFEFEDED..."""
    # Define the extended pattern: C D C B C B A B A G A G F G F E F E D E D
    # MIDI notes: C=60, D=62, B=59, A=57, G=55, F=53, E=52
    base_pattern = [
        60, 62, 60,  # C D C
        59, 60, 59,  # B C B
        57, 59, 57,  # A B A
        55, 57, 55,  # G A G
        53, 55, 53,  # F G F
        52, 53, 52,  # E F E
        62, 52, 62   # D E D
    ]

    # Extend the pattern to desired length
    extended_pattern = []
    for i in range(length):
        extended_pattern.append(base_pattern[i % len(base_pattern)])

    return extended_pattern

def create_triplet_mi_plot(ax):
    """Create mutual information plot for triplet pattern"""
    # Generate the sequence
    sequence_length = 42000  # Increased length for better statistics
    triplet_sequence = generate_triplet_pattern(sequence_length)

    # Calculate mutual information for lags 0-24
    lags = range(0, 25)
    mi_values = []

    for tau in lags:
        mi = calculate_mutual_information(triplet_sequence, tau)
        mi_values.append(mi)

    # Create the plot in black
    ax.plot(lags, mi_values, 'k-', linewidth=2, marker='o', markersize=3, color='black')
    ax.set_xlabel('τ (lag length)', fontsize=20)
    ax.set_ylabel('I(τ) (bits)', fontsize=20)
    ax.grid(True, alpha=0.3)

    # Set y-axis ticks to actual values
    unique_values = sorted(list(set(mi_values)))
    ax.set_yticks([1.9,2.8])
    ax.set_xticks([0,3,6,9,12,15,18,21,24])
    ax.tick_params(axis='both', which='major', labelsize=18)

    return mi_values

# Load and process data (your original code)
datasets = {}
for dataset_type, data_dir in DATA_DIRS.items():
    data_frames = {}
    for file in [f for f in os.listdir(data_dir) if f.endswith(".csv")]:
        try:
            # Read CSV with proper handling of list-like columns
            df = pd.read_csv(os.path.join(data_dir, file), converters={'I_list': safe_convert_to_list})

            # Ensure we have the required columns
            if 'I_list' not in df.columns or 'length' not in df.columns:
                print(f"Warning: Required columns missing in {file}")
                continue

            # Filter by length
            df = df[df["length"] > 100]
            if len(df) == 0:
                continue

            # Get composer name
            composer = os.path.splitext(file)[0].split('_')[0]
            if composer not in composer_colors:
                continue

            if composer not in data_frames:
                data_frames[composer] = []
            data_frames[composer].append(df)
        except Exception as e:
            print(f"Error loading {file}: {e}")

    # Combine all pieces for each composer
    for composer in data_frames:
        data_frames[composer] = pd.concat(data_frames[composer])
    datasets[dataset_type] = data_frames

# Create 4x2 grid figure with improved spacing
plt.figure(figsize=(18, 20))
plt.rcParams.update({
    'font.size': 18,
    'axes.titlesize': 22,
    'axes.labelsize': 20,  # +2pt from 18
    'xtick.labelsize': 18,  # +2pt from 16
    'ytick.labelsize': 18,  # +2pt from 16
    'legend.fontsize': 18
})
gs = gridspec.GridSpec(4, 2, wspace=0.3, hspace=0.4,
                       left=0.08, right=0.92, top=0.95, bottom=0.15)

# =============================================
# Row 0: Additional panels with proper alignment
# =============================================

# Panel 0 (top left): Load and display top_left.png
ax0 = plt.subplot(gs[0, 0])
try:
    img = imread('top_left.png')
    ax0.imshow(img)
    ax0.set_title('(a) Triplet Pattern: Score', pad=10)
    # Add box around image but no ticks
    ax0.set_xticks([])
    ax0.set_yticks([])
    for spine in ax0.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(1)
        spine.set_color('black')
except FileNotFoundError:
    ax0.text(0.5, 0.5, 'top_left.png\nnot found', ha='center', va='center',
             transform=ax0.transAxes, fontsize=18)
    ax0.set_title('(a) Triplet Pattern: Score', pad=10)
    ax0.set_xlim(0, 1)
    ax0.set_ylim(0, 1)
    ax0.set_xticks([])
    ax0.set_yticks([])
    for spine in ax0.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(1)
        spine.set_color('black')

# Store the position of the left panel for matching
left_panel_pos = ax0.get_position()

# Panel 1 (top right): Triplet pattern mutual information
ax1 = plt.subplot(gs[0, 1])
triplet_mi_values = create_triplet_mi_plot(ax1)
ax1.set_title('(b) Triplet Pattern: MI between lagged notes', pad=10)

# Match the dimensions of the left panel
right_panel_pos = ax1.get_position()
ax1.set_position([right_panel_pos.x0, left_panel_pos.y0,
                  left_panel_pos.width, left_panel_pos.height])

# =============================================
# Row 1: I(tau) vs tau plots
# =============================================

def create_i_tau_plot(ax, dataset_type, title):
    composer_data = {}

    # Process each composer's data
    for composer, df in datasets[dataset_type].items():
        all_i_lists = []
        if 'I_list' not in df.columns:
            continue

        for i_list in df['I_list']:
            if isinstance(i_list, (list, np.ndarray)) and len(i_list) >= 10:
                all_i_lists.append(i_list[:10])  # Take first 10 values

        if all_i_lists:
            composer_data[composer] = {'all_i_lists': all_i_lists}

    # Plot each composer's data
    for composer, color in composer_colors.items():
        if composer not in composer_data.keys():
            continue
        data = composer_data[composer]
        i_array = np.array(data['all_i_lists'])
        means = np.mean(i_array, axis=0)
        std_devs = np.std(i_array, axis=0)

        ax.plot(range(1, 11), means, color=color, label=composer.capitalize())
        ax.fill_between(range(1, 11), means-std_devs, means+std_devs, color=color, alpha=0.1)

    ax.set_xlabel("τ (lag length)", fontsize=20)
    ax.set_ylabel("I(τ) (bits)", fontsize=20)
    ax.set_title(title, pad=10)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, None)
    ax.tick_params(axis='both', which='major', labelsize=18)

# Panel 2: Sonatas I(tau) vs tau
ax2 = plt.subplot(gs[1, 0])
create_i_tau_plot(ax2, 'sonata', "(c) Sonatas: MI between lagged notes")

# Panel 3: Quartets I(tau) vs tau
ax3 = plt.subplot(gs[1, 1])
create_i_tau_plot(ax3, 'quartet', "(d) Quartets: MI between lagged notes")

# =============================================
# KDE plot function with confidence intervals
# =============================================
def create_kde_plot_with_ci(ax, dataset_type, column, xlabel, title, n_boot=100):
    """Create KDE plot with bootstrap confidence intervals"""
    for composer, color in composer_colors.items():
        if composer in datasets[dataset_type]:
            values = datasets[dataset_type][composer][column].dropna().values
            if len(values) > 0:
                # Create common grid for all KDEs
                x_min, x_max = values.min(), values.max()
                x_range = x_max - x_min
                x_grid = np.linspace(x_min - 0.1*x_range, x_max + 0.1*x_range, 100)

                # Calculate main KDE
                from scipy.stats import gaussian_kde
                kde = gaussian_kde(values)
                y_main = kde(x_grid)

                # Plot main KDE line
                ax.plot(x_grid, y_main, color=color, linewidth=2, label=composer.capitalize())

                # Bootstrap for confidence intervals
                if n_boot > 0 and len(values) > 5:
                    bootstrap_kdes = []
                    for i in range(n_boot):
                        sample = np.random.choice(values, size=len(values), replace=True)
                        try:
                            kde_boot = gaussian_kde(sample)
                            bootstrap_kdes.append(kde_boot(x_grid))
                        except:
                            continue

                    if bootstrap_kdes:
                        bootstrap_kdes = np.array(bootstrap_kdes)
                        lower = np.percentile(bootstrap_kdes, 2.5, axis=0)
                        upper = np.percentile(bootstrap_kdes, 97.5, axis=0)
                        ax.fill_between(x_grid, lower, upper, color=color, alpha=0.1)

    ax.set_xlabel(xlabel, fontsize=20)
    ax.set_ylabel("Density", fontsize=20)
    ax.set_title(title, pad=10)
    ax.grid(True, alpha=0.3)
    ax.tick_params(axis='both', which='major', labelsize=18)

# =============================================
# Row 2: Lambda KDE plots
# =============================================

# Panel 4: Sonatas decay constant
ax4 = plt.subplot(gs[2, 0])
create_kde_plot_with_ci(ax4, 'sonata', 'decay_constant', "Decay constant λ",
                       "(e) Sonatas: Information Decay Rate")

# Panel 5: Quartets decay constant
ax5 = plt.subplot(gs[2, 1])
create_kde_plot_with_ci(ax5, 'quartet', 'decay_constant', "Decay constant λ",
                       "(f) Quartets: Information Decay Rate")

# =============================================
# Row 3: MI ratio KDE plots
# =============================================

# Panel 6: Sonatas MI ratio
ax6 = plt.subplot(gs[3, 0])
create_kde_plot_with_ci(ax6, 'sonata', 'I1_over_I2', "I(1)/I(2)",
                       "(g) Sonatas: Mutual Information Ratio")

# Panel 7: Quartets MI ratio
ax7 = plt.subplot(gs[3, 1])
create_kde_plot_with_ci(ax7, 'quartet', 'I1_over_I2', "I(1)/I(2)",
                       "(h) Quartets: Mutual Information Ratio")

# Add centered legend at the bottom
legend_elements = []
for composer, color in composer_colors.items():
    legend_elements.append(plt.Line2D([0], [0], color=color, lw=3, label=composer.capitalize()))

# Create properly centered legend
fig = plt.gcf()
legend = fig.legend(legend_elements, [elem.get_label() for elem in legend_elements],
                   loc='lower center', bbox_to_anchor=(0.5, 0.02), ncol=4,
                   title='Composer Legend', title_fontsize=18, fontsize=18)
legend.get_title().set_fontweight('bold')

# Final adjustments and saving
plt.tight_layout()
plt.savefig(os.path.join(PANEL_DIR, "mutual_info_grid_extended.pdf"),
           dpi=300, bbox_inches='tight')
plt.close()

print("Successfully created 4x2 panel figure at:", os.path.join(PANEL_DIR, "mutual_info_grid_extended.pdf"))

# Print summary of loaded data
print("\nData summary:")
for dataset_type, composers in datasets.items():
    print(f"\n{dataset_type.capitalize()}:")
    for composer, df in composers.items():
        print(f"  {composer}: {len(df)} pieces")

# Print triplet pattern MI summary
print(f"\nTriplet pattern MI summary:")
print(f"Maximum MI: {max(triplet_mi_values):.4f} at lag {triplet_mi_values.index(max(triplet_mi_values))}")
print(f"Extended pattern: C-D-C-B-C-B-A-B-A-G-A-G-F-G-F-E-F-E-D-E-D (repeating)")
print(f"Pattern length: 21 notes")
