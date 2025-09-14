import os
import pandas as pd
import numpy as np
from pathlib import Path
import ast
from scipy.stats import ttest_ind
from itertools import combinations

# ----------------------------
# Directory setup
# ----------------------------
DATA_DIRS = {
    "sonata": "sonata_csvs",
    "quartet": "quartet_csvs",
    "mtd_sonata": "MTD_csvs/sonatas",
    "mtd_quartet": "MTD_csvs/quartets"
}

composer_colors = {
    "mozart": "#d62728",
    "haydn": "#1f77b4",
    "beethoven": "#2ca02c",
    "schubert": "#ff7f0e"
}

COMPOSERS = list(composer_colors.keys())

# ----------------------------
# Helper functions
# ----------------------------
def safe_convert_to_list(x):
    try:
        if isinstance(x, str):
            return ast.literal_eval(x)
        return x
    except:
        return None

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

# ----------------------------
# Load all datasets
# ----------------------------
datasets = {}

# Load MI datasets (sonata_csvs, quartet_csvs)
for dataset_type in ["sonata", "quartet"]:
    data_dir = DATA_DIRS[dataset_type]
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
            df = pd.read_csv(filepath, converters={'I_list': safe_convert_to_list})
            if 'length' not in df.columns:
                print(f"Skipping {file}: missing length column.")
                continue
            df = df[df['length'] > 100]
            if len(df) == 0:
                continue
            data_frames[composer] = df
        except Exception as e:
            print(f"Error loading {file}: {e}")
    datasets[dataset_type] = data_frames

# Load MTD datasets
for dataset_type in ["mtd_sonata", "mtd_quartet"]:
    data_dir = DATA_DIRS[dataset_type]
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
            # Only add phi columns if the base columns exist
            if 'phi2' in df.columns:
                df['phi2_0'] = extract_phi_component(df, 'phi2', 0)
            if 'phi3' in df.columns:
                df['phi3_0'] = extract_phi_component(df, 'phi3', 0)
            data_frames[composer] = df
        except Exception as e:
            print(f"Error reading {file}: {e}")
    datasets[dataset_type] = data_frames

# ----------------------------
# Unified analysis function
# ----------------------------
def generate_combined_analysis():
    """Generate all Mozart vs Others analyses in compact format"""

    analyses = [
        # (dataset_key, column, display_name, label)
        ("sonata", "decay_constant", "Decay Constant", "decay"),
        ("sonata", "I1_over_I2", "I(1)/I(2)", "i1i2"),
        ("sonata", "LLR", "LLR", "llr"),
        ("sonata", "BIC1-BIC2", "BIC1-BIC2", "bic"),
        ("mtd_sonata", "phi2_0", "$\\beta_1$ (MTD-2)", "beta1mtd2"),
        ("mtd_sonata", "phi3_0", "$\\beta_1$ (MTD-3)", "beta1mtd3")
    ]

    tables = []

    for dataset_key, column, display_name, label in analyses:
        table_lines = []
        table_lines.extend([
            f"\\begin{{table}}[h!]",
            "\\centering",
            f"\\caption{{{display_name} Summary Statistics and Comparisons}}",
            f"\\label{{{label}}}",
            "\\begin{tabular}{llcccc}",
            "\\toprule",
            "Dataset & Group & Mean & Std. Dev. & N & $t$-test (Mozart vs Others) \\\\",
            "\\midrule"
        ])

        # Process both sonata and quartet datasets
        dataset_types = ["sonata", "quartet"] if "sonata" == dataset_key else ["mtd_sonata", "mtd_quartet"]
        dataset_names = ["Sonata", "Quartet"]

        for i, (dt, dn) in enumerate(zip(dataset_types, dataset_names)):
            if dt not in datasets or not datasets[dt]:
                continue

            # Get Mozart data
            mozart_data = None
            if 'mozart' in datasets[dt] and column in datasets[dt]['mozart'].columns:
                mozart_vals = datasets[dt]['mozart'][column].dropna().values
                if len(mozart_vals) > 0:
                    mozart_data = (np.mean(mozart_vals), np.std(mozart_vals), len(mozart_vals))

            # Get Others data (combine H+B+S, or H+B for quartet if S not available)
            others_dfs = []
            others_composers = []
            for composer in ['haydn', 'beethoven', 'schubert']:
                if composer in datasets[dt] and column in datasets[dt][composer].columns:
                    others_dfs.append(datasets[dt][composer])
                    others_composers.append(composer[0].upper())

            others_data = None
            t_test_result = None

            if others_dfs:
                combined_others = pd.concat(others_dfs, ignore_index=True)
                if column in combined_others.columns:
                    others_vals = combined_others[column].dropna().values
                    if len(others_vals) > 0:
                        others_data = (np.mean(others_vals), np.std(others_vals), len(others_vals))

                        # Perform t-test if both groups have data
                        if mozart_data and len(mozart_vals) > 1 and len(others_vals) > 1:
                            t_test = ttest_ind(mozart_vals, others_vals, equal_var=False)
                            t_test_result = (t_test.statistic, t_test.pvalue, t_test.df)

            # Add rows to table
            if mozart_data:
                others_label = "Others (" + "+".join(others_composers) + ")"

                # Mozart row
                if t_test_result:
                    t_stat, p_val, df = t_test_result
                    p_formatted = format_pvalue_scientific(p_val)
                    ttest_cell = f"\\multirow{{2}}{{*}}{{$t = {t_stat:.2f},\\, p = {p_formatted},\\, df = {df:.2f}$}}"
                else:
                    ttest_cell = "\\multirow{2}{*}{N/A}"

                table_lines.append(f"{dn} & Mozart & {mozart_data[0]:.4f} & {mozart_data[1]:.4f} & {mozart_data[2]} & {ttest_cell} \\\\")

                # Others row
                if others_data:
                    table_lines.append(f"       & {others_label} & {others_data[0]:.4f} & {others_data[1]:.4f} & {others_data[2]} & \\\\")
                else:
                    table_lines.append(f"       & {others_label} & N/A & N/A & 0 & \\\\")

                if i == 0:  # Add midrule after first dataset
                    table_lines.append("\\midrule")

        table_lines.extend([
            "\\bottomrule",
            "\\end{tabular}",
            "\\end{table}",
            ""
        ])

        tables.append("\n".join(table_lines))

    return "\n".join(tables)

# ----------------------------
# Pairwise comparison function
# ----------------------------
def generate_pairwise_tables():
    """Generate pairwise comparison tables for all metrics"""

    analyses = [
        # (dataset_keys, column, display_name)
        (["sonata", "quartet"], "decay_constant", "Decay Constant"),
        (["sonata", "quartet"], "I1_over_I2", "I(1)/I(2)"),
        (["sonata", "quartet"], "LLR", "LLR"),
        (["sonata", "quartet"], "BIC1-BIC2", "BIC1-BIC2"),
        (["mtd_sonata", "mtd_quartet"], "phi2_0", "$\\beta_1$ (MTD-2)"),
        (["mtd_sonata", "mtd_quartet"], "phi3_0", "$\\beta_1$ (MTD-3)")
    ]

    tables = []

    for dataset_keys, column, display_name in analyses:
        table_lines = []
        table_lines.extend([
            f"\\begin{{table}}[h!]",
            "\\centering",
            f"\\caption{{Pairwise Comparisons: {display_name}}}",
            "\\begin{tabular}{llllc}",
            "\\toprule",
            "Dataset & Composer 1 & Composer 2 & $t$-statistic & $p$-value \\\\",
            "\\midrule"
        ])

        dataset_names = ["Sonata", "Quartet"]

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
                    t_test = ttest_ind(vals1, vals2, equal_var=False)
                    corrected_p = t_test.pvalue  * 9 # Bonferroni correction for 9 comparisons
                    corrected_p = min(corrected_p, 1.0)  # Cap at 1.0

                    dataset_cell = dataset_name if first_comparison else ""
                    first_comparison = False

                    # Bold t-statistic if corrected p < 0.05
                    t_stat_formatted = f"\\textbf{{{t_test.statistic:.3f}}}" if corrected_p < 0.05 else f"{t_test.statistic:.3f}"
                    p_formatted = format_pvalue_scientific(t_test.pvalue)
                    table_lines.append(f"{dataset_cell} & {c1.capitalize()} & {c2.capitalize()} & {t_stat_formatted} & {p_formatted} \\\\")

            if dataset_key == dataset_keys[0]:  # Add midrule after first dataset
                table_lines.append("\\midrule")

        table_lines.extend([
            "\\bottomrule",
            "\\end{tabular}",
            "\\end{table}",
            ""
        ])

        tables.append("\n".join(table_lines))

    return "\n".join(tables)

# ----------------------------
# Summary statistics function
# ----------------------------
def generate_summary_statistics_tables():
    """Generate summary statistics tables for each metric across all composers"""

    analyses = [
        # (dataset_keys, column, display_name)
        (["sonata", "quartet"], "decay_constant", "Decay Constant"),
        (["sonata", "quartet"], "I1_over_I2", "I(1)/I(2)"),
        (["sonata", "quartet"], "LLR", "LLR"),
        (["sonata", "quartet"], "BIC1-BIC2", "BIC1-BIC2"),
        (["mtd_sonata", "mtd_quartet"], "phi2_0", "$\\beta_1$ (MTD-2)"),
        (["mtd_sonata", "mtd_quartet"], "phi3_0", "$\\beta_1$ (MTD-3)")
    ]

    tables = []

    for dataset_keys, column, display_name in analyses:
        table_lines = []
        table_lines.extend([
            f"\\begin{{table}}[h!]",
            "\\centering",
            f"\\caption{{Summary Statistics: {display_name}}}",
            "\\begin{tabular}{llcccc}",
            "\\toprule",
            "Dataset & Composer & Mean & Std. Dev. & N & Min--Max \\\\",
            "\\midrule"
        ])

        dataset_names = ["Sonata", "Quartet"]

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
                            std_val = np.std(vals)
                            n_val = len(vals)
                            min_val = np.min(vals)
                            max_val = np.max(vals)

                            dataset_cell = dataset_name if first_row else ""
                            first_row = False

                            table_lines.append(f"{dataset_cell} & {composer.capitalize()} & {mean_val:.4f} & {std_val:.4f} & {n_val} & {min_val:.3f}--{max_val:.3f} \\\\")

            if dataset_key == dataset_keys[0]:  # Add midrule after first dataset
                table_lines.append("\\midrule")

        table_lines.extend([
            "\\bottomrule",
            "\\end{tabular}",
            "\\end{table}",
            ""
        ])

        tables.append("\n".join(table_lines))

    return "\n".join(tables)

# ----------------------------
# Generate all output
# ----------------------------

print("% Mozart vs Others Analysis")
print("% ==========================")
print(generate_combined_analysis())

print("% Summary Statistics by Composer")
print("% ===============================")
print(generate_summary_statistics_tables())

print("% Pairwise Comparisons")
print("% ====================")
print(generate_pairwise_tables())
