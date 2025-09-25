import os
import pandas as pd
import numpy as np
from pathlib import Path
from scipy.stats import ttest_ind
from itertools import combinations

# ----------------------------
# Directories and Config
# ----------------------------
DATA_DIRS = {
    "sonata": "MTD_csvs/sonatas",
    "quartet": "MTD_csvs/quartets",
}

composer_colors = {
    "mozart": "#d62728",
    "haydn": "#1f77b4",
    "beethoven": "#2ca02c",
    "schubert": "#ff7f0e"
}

COMPOSERS = list(composer_colors.keys())

# ----------------------------
# Helper Functions
# ----------------------------
def extract_phi_component(df, colname, index):
    def get_val(x):
        try:
            parts = str(x).split(";")
            if len(parts) > index:
                return float(parts[index])
        except:
            return np.nan
        return np.nan
    return df[colname].apply(get_val)

def format_pvalue_scientific(p_val):
    """Format p-value in scientific notation like 1.83×10^{-7}"""
    if p_val < 0.001:
        exp = int(np.floor(np.log10(p_val)))
        mantissa = p_val / (10 ** exp)
        return f"{mantissa:.2f}\\!\\times\\!10^{{{exp}}}"
    else:
        return f"{p_val:.3f}"

def welch_ttest(vals1, vals2):
    """Perform Welch's t-test (unequal variances) and return t-statistic, p-value, and df"""
    result = ttest_ind(vals1, vals2, equal_var=False)

    # ttest_ind returns df directly when equal_var=False
    return result.statistic, result.pvalue, result.df

# ----------------------------
# Load CSVs
# ----------------------------
datasets = {}
for dataset_type, data_dir in DATA_DIRS.items():
    data_frames = {}
    for file in os.listdir(data_dir):
        if not file.endswith(".csv"):
            continue
        filepath = os.path.join(data_dir, file)
        composer = os.path.splitext(file)[0].lower()
        for option in COMPOSERS:
            if composer.startswith(option):
                composer = option
        if composer not in COMPOSERS:
            continue
        try:
            df = pd.read_csv(filepath)
            # phi_3_2 is beta_2, phi_3_1 is beta_3 from MTD-3
            df['phi_3_2'] = extract_phi_component(df, 'phi3', 2)  # beta_2
            df['phi_3_1'] = extract_phi_component(df, 'phi3', 1)  # beta_3
            data_frames[composer] = df
        except Exception as e:
            print(f"Error reading {file}: {e}")
    datasets[dataset_type] = data_frames

# ----------------------------
# Summary Statistics Function
# ----------------------------
def generate_summary_statistics_table(column, parameter_name, label):
    """Generate summary statistics table in the desired format"""
    table_lines = [
        "\\begin{table}[h!]",
        "\\centering",
        f"\\caption{{Summary Statistics: ${parameter_name}$ (MTD-3)}}",
        f"\\label{{{label}}}",
        "\\begin{tabular}{llcccc}",
        "\\toprule",
        "Dataset & Composer & Mean & Std. Dev. & N & Min--Max \\\\",
        "\\midrule"
    ]

    dataset_names = ["Sonata", "Quartet"]
    dataset_keys = ["sonata", "quartet"]

    for dataset_key, dataset_name in zip(dataset_keys, dataset_names):
        if dataset_key not in datasets:
            continue

        first_row = True
        for composer in COMPOSERS:
            if composer in datasets[dataset_key]:
                data = datasets[dataset_key][composer]
                if column in data.columns:
                    vals = data[column].dropna().values
                    if len(vals) > 0:
                        mean_val = np.mean(vals)
                        std_val = np.std(vals, ddof=1)  # Sample std dev
                        n_val = len(vals)
                        min_val = np.min(vals)
                        max_val = np.max(vals)

                        dataset_cell = dataset_name if first_row else ""
                        first_row = False

                        table_lines.append(f" & {composer.capitalize()} & {mean_val:.4f} & {std_val:.4f} & {n_val} & {min_val:.3f}--{max_val:.3f} \\\\")
                        if first_row:
                            table_lines[-1] = f"{dataset_cell}{table_lines[-1]}"

        if dataset_key == dataset_keys[0]:  # Add midrule after first dataset
            table_lines.append("\\midrule")

    table_lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
        ""
    ])

    return "\n".join(table_lines)

# ----------------------------
# Pairwise Comparisons Function
# ----------------------------
def generate_pairwise_table(column, parameter_name, label):
    """Generate pairwise comparison table in the desired format"""
    table_lines = [
        "\\begin{table}[h!]",
        "\\centering",
        f"\\caption{{Pairwise Comparisons: ${parameter_name}$ (MTD-3)}}",
        f"\\label{{{label}}}",
        "\\begin{tabular}{llllcc}",
        "\\toprule",
        "Dataset & Composer 1 & Composer 2 & $t$-statistic & df & $p$-value \\\\",
        "\\midrule"
    ]

    dataset_names = ["Sonata", "Quartet"]
    dataset_keys = ["sonata", "quartet"]

    # Bonferroni correction threshold (assuming 6 comparisons per dataset)
    bonferroni_alpha = 0.05 / 6

    for dataset_key, dataset_name in zip(dataset_keys, dataset_names):
        if dataset_key not in datasets:
            continue

        available_composers = [c for c in COMPOSERS if c in datasets[dataset_key]]

        first_comparison = True
        for c1, c2 in combinations(available_composers, 2):
            data1 = datasets[dataset_key][c1]
            data2 = datasets[dataset_key][c2]

            if column not in data1.columns or column not in data2.columns:
                continue

            vals1 = data1[column].dropna().values
            vals2 = data2[column].dropna().values

            if len(vals1) > 1 and len(vals2) > 1:
                t_stat, p_val, df_welch = welch_ttest(vals1, vals2)

                dataset_cell = dataset_name if first_comparison else ""
                first_comparison = False

                # Bold t-statistic if p < bonferroni threshold
                if p_val < bonferroni_alpha:
                    t_stat_formatted = f"\\textbf{{{t_stat:.3f}}}"
                else:
                    t_stat_formatted = f"{t_stat:.3f}"

                p_formatted = format_pvalue_scientific(p_val)

                row = f" & {c1.capitalize()} & {c2.capitalize()} & {t_stat_formatted} & {df_welch:.1f} & {p_formatted} \\\\"
                if dataset_cell:
                    row = f"{dataset_cell}{row}"
                table_lines.append(row)

        if dataset_key == dataset_keys[0]:  # Add midrule after first dataset
            table_lines.append("\\midrule")

    table_lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
        ""
    ])

    return "\n".join(table_lines)

# ----------------------------
# Generate Tables for β₂ and β₃ (MTD-3)
# ----------------------------

print("% β₂ (MTD-3) Summary Statistics")
print("% ===============================")
print(generate_summary_statistics_table('phi_3_2', '\\beta_2', 'sum_beta2_mtd3'))

print("% β₃ (MTD-3) Summary Statistics")
print("% ===============================")
print(generate_summary_statistics_table('phi_3_1', '\\beta_3', 'sum_beta3_mtd3'))

print("% β₂ (MTD-3) Pairwise Comparisons")
print("% =================================")
print(generate_pairwise_table('phi_3_2', '\\beta_2', 'pair_beta2_mtd3'))

print("% β₃ (MTD-3) Pairwise Comparisons")
print("% =================================")
print(generate_pairwise_table('phi_3_1', '\\beta_3', 'pair_beta3_mtd3'))
