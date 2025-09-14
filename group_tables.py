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
def generate_combined_analysis(special_one):
    """Generate all Mozart vs Others analyses in compact format"""

    analyses = [
        # (dataset_key, column, display_name, label)
        ("sonata", "decay_constant", "Negative Decay Constant", "decay"),
        ("sonata", "I1_over_I2", "Negative I(1)/I(2)", "i1i2"),
        ("sonata", "LLR", "LLR", "llr"),
        ("sonata", "BIC1-BIC2", "BIC1-BIC2", "bic"),
        ("mtd_sonata", "phi2_0", "Negative $\\beta_1$ (MTD-2)", "beta1mtd2"),
        ("mtd_sonata", "phi3_0", "Negative $\\beta_1$ (MTD-3)", "beta1mtd3")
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
            f"Dataset & Group & Mean & Std. Dev. & N & $t$-test ({special_one} vs Others) \\\\",
            "\\midrule"
        ])

        # Process both sonata and quartet datasets
        dataset_types = ["sonata", "quartet"] if "sonata" == dataset_key else ["mtd_sonata", "mtd_quartet"]
        dataset_names = ["Sonata", "Quartet"]

        for i, (dt, dn) in enumerate(zip(dataset_types, dataset_names)):
            if dt not in datasets or not datasets[dt]:
                continue

            # Get special data
            special_data = None
            if special_one in datasets[dt] and column in datasets[dt][special_one].columns:
                special_vals = datasets[dt][special_one][column].dropna().values
                if display_name.startswith("Negative"):
                    special_vals = -special_vals
                if len(special_vals) > 0:
                    special_data = (np.mean(special_vals), np.std(special_vals), len(special_vals))

            # Get Others data (combine H+B+S, or H+B for quartet if S not available)
            others_dfs = []
            others_composers = []
            for composer in ['mozart','haydn', 'beethoven', 'schubert']:
                if composer!= special_one:
                    if composer in datasets[dt] and column in datasets[dt][composer].columns:
                        others_dfs.append(datasets[dt][composer])
                        others_composers.append(composer[0].upper())

            others_data = None
            t_test_result = None

            if others_dfs:
                combined_others = pd.concat(others_dfs, ignore_index=True)
                if column in combined_others.columns:
                    others_vals = combined_others[column].dropna().values
                    if display_name.startswith("Negative"):
                        others_vals = -others_vals
                    if len(others_vals) > 0:
                        others_data = (np.mean(others_vals), np.std(others_vals), len(others_vals))

                        # Perform t-test if both groups have data
                        if special_data and len(special_vals) > 1 and len(others_vals) > 1:
                            t_test = ttest_ind(special_vals, others_vals, equal_var=False)
                            t_test_result = (t_test.statistic, t_test.pvalue, t_test.df)

            # Add rows to table
            if special_data:
                others_label = "Others (" + "+".join(others_composers) + ")"

                # Mozart row
                if t_test_result:
                    t_stat, p_val, df = t_test_result
                    corrected_p_val = p_val*12
                    p_formatted = format_pvalue_scientific(p_val)
                    if corrected_p_val >= 0.05:
                        ttest_cell = f"\\multirow{{2}}{{*}}{{$t = {t_stat:.2f},\\, p = {p_formatted},\\, df = {df:.2f}$}}"
                    else:
                        ttest_cell = f"\\multirow{{2}}{{*}}{{$t = " + "\\textbf{" + f"{t_stat:.2f}" + "}" + f",\\, p = {p_formatted},\\, df = {df:.2f}$}}"
                else:
                    ttest_cell = "\\multirow{2}{*}{N/A}"

                table_lines.append(f"{dn} & {special_one} & {special_data[0]:.4f} & {special_data[1]:.4f} & {special_data[2]} & {ttest_cell} \\\\")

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
# Generate all output
# ----------------------------

print("% Special vs Others Analysis")
print("% ==========================")
print(generate_combined_analysis('mozart'))
print(generate_combined_analysis('beethoven'))
print(generate_combined_analysis('haydn'))
print(generate_combined_analysis('schubert'))


# ----------------------------
# Unified big table analysis function
# ----------------------------
def generate_big_table_analysis(special_one):
    """Generate one big table for a composer, captions as section rows"""

    analyses = [
        # (dataset_key, column, display_name, label)
        ("sonata", "decay_constant", "Negative Decay Constant", "decay"),
        ("sonata", "I1_over_I2", "Negative I(1)/I(2)", "i1i2"),
        ("sonata", "LLR", "LLR", "llr"),
        ("sonata", "BIC1-BIC2", "BIC1-BIC2", "bic"),
        ("mtd_sonata", "phi2_0", "Negative $\\beta_1$ (MTD-2)", "beta1mtd2"),
        ("mtd_sonata", "phi3_0", "Negative $\\beta_1$ (MTD-3)", "beta1mtd3")
    ]

    table_lines = [
        "\\begin{table}[h!]",
        "\\centering",
        f"\\caption{{Summary Statistics and Comparisons for {special_one.capitalize()}}}",
        f"\\label{{tab:{special_one}_summary}}",
        "\\begin{tabular}{llcccc}",
        "\\toprule",
        f"Feature & Group & Mean & Std. Dev. & N & $t$-test ({special_one} vs Others) \\\\",
        "\\midrule"
    ]

    for dataset_key, column, display_name, label in analyses:
        # Section row for feature
        table_lines.append(f"\\multicolumn{{6}}{{l}}{{\\textbf{{{display_name}}}}} \\\\")
        table_lines.append("\\midrule")

        # Process both sonata and quartet datasets
        dataset_types = ["sonata", "quartet"] if "sonata" == dataset_key else ["mtd_sonata", "mtd_quartet"]
        dataset_names = ["Sonata", "Quartet"]

        for i, (dt, dn) in enumerate(zip(dataset_types, dataset_names)):
            if dt not in datasets or not datasets[dt]:
                continue

            # Get special data
            special_data = None
            if special_one in datasets[dt] and column in datasets[dt][special_one].columns:
                special_vals = datasets[dt][special_one][column].dropna().values
                if display_name.startswith("Negative"):
                    special_vals = -special_vals
                if len(special_vals) > 0:
                    special_data = (np.mean(special_vals), np.std(special_vals), len(special_vals))

            # Get Others data
            others_dfs = []
            others_composers = []
            for composer in COMPOSERS:
                if composer != special_one:
                    if composer in datasets[dt] and column in datasets[dt][composer].columns:
                        others_dfs.append(datasets[dt][composer])
                        others_composers.append(composer[0].upper())

            others_data = None
            t_test_result = None

            if others_dfs:
                combined_others = pd.concat(others_dfs, ignore_index=True)
                if column in combined_others.columns:
                    others_vals = combined_others[column].dropna().values
                    if display_name.startswith("Negative"):
                        others_vals = -others_vals
                    if len(others_vals) > 0:
                        others_data = (np.mean(others_vals), np.std(others_vals), len(others_vals))

                        if special_data and len(special_vals) > 1 and len(others_vals) > 1:
                            t_test = ttest_ind(special_vals, others_vals, equal_var=False)
                            t_test_result = (t_test.statistic, t_test.pvalue, t_test.df)

            if special_data:
                others_label = "Others (" + "+".join(others_composers) + ")"

                # Special row
                if t_test_result:
                    t_stat, p_val, df = t_test_result
                    corrected_p_val = p_val*12
                    p_formatted = format_pvalue_scientific(p_val)
                    if corrected_p_val >= 0.05:
                        ttest_cell = f"\\multirow{{2}}{{*}}{{$t = {t_stat:.2f},\\, p = {p_formatted},\\, df = {df:.2f}$}}"
                    else:
                        ttest_cell = f"\\multirow{{2}}{{*}}{{$t = " + "\\textbf{" + f"{t_stat:.2f}" + "}" + f",\\, p = {p_formatted},\\, df = {df:.2f}$}}"
                else:
                    ttest_cell = "\\multirow{2}{*}{N/A}"

                table_lines.append(f"{dn} & {special_one} & {special_data[0]:.4f} & {special_data[1]:.4f} & {special_data[2]} & {ttest_cell} \\\\")

                # Others row
                if others_data:
                    table_lines.append(f"       & {others_label} & {others_data[0]:.4f} & {others_data[1]:.4f} & {others_data[2]} & \\\\")
                else:
                    table_lines.append(f"       & {others_label} & N/A & N/A & 0 & \\\\")

        table_lines.append("\\midrule")

    table_lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
        ""
    ])

    return "\n".join(table_lines)

# ----------------------------
# Generate big tables for all composers
# ----------------------------
for composer in COMPOSERS:
    print(generate_big_table_analysis(composer))

