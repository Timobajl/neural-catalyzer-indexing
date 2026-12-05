"""
Prints the rows of the tables of Appendix E: recall@10 at the budget of the Spearman
figures and, below it, the largest recall@10 of the search sweep.

Usage (from the repository root): python plots/extract_grid_table.py
"""

from decimal import Decimal, ROUND_HALF_UP

from common import load_results, space_name
from generate_spearman_figure import BUDGETS, recall_at_budget

# (label, index, result CSVs, build configuration column, parameter in the label)
INDEXES = [
    ("IVFFlat",            "ivfflat", "ivf_results_*.csv",  "nlist",      "\\texttt{nlist}"),
    ("HNSW",               "hnsw",    "hnsw_results_*.csv", "M",          "\\(M\\)"),
    ("LMI",                "lmi",     "lmi_results_*.csv",  "n_buckets",  "\\texttt{n\\_buckets}"),
    ("NeuralLSH",          "nlsh",    "nlsh_results_*.csv", "n_clusters", "bins"),
    ("Neural Partitioner", "np",      "np_results_*.csv",   "n_bins",     "bins"),
]

# Table columns: Original and the catalyzer spaces at the selected lambda
COLUMNS = {
    "bigann": ["original", "catalyzer16_0_01", "catalyzer32_0_0007", "catalyzer64_0_0002", "catalyzer128_0_0001"],
    "deep1b": ["original", "catalyzer16_0_02", "catalyzer32_0_005", "catalyzer64_0_0002", "catalyzer96_0_0002"],
    "laion":  ["original", "catalyzer16_0_1", "catalyzer32_0_001", "catalyzer64_0_0002", "catalyzer128_0_001",
               "catalyzer768_0_0005"],
}

# Bins per level of NeuralLSH (n_clusters) and the leaf count of the Neural Partitioner (n_bins)
BINS_PER_LEVEL = {16: 16, 32: 32, 100: 100, 256: 16, 1024: 32, 10000: 100}


def pct(value):
    """Percent with one decimal, halves rounded up."""
    return str((Decimal(repr(float(value))) * 100).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def config_label(index, config):
    """The build configuration as printed in the table."""
    if index in ("nlsh", "np"):
        x = BINS_PER_LEVEL[config]
        return f"\\({x}{{\\times}}{x}\\)"
    return f"{config:,}".replace(",", "\\,")


def main():
    for ds, spaces in COLUMNS.items():
        print(f"\n% {ds}, budget {BUDGETS[ds]:,}")
        for i, (label, index, pattern, col, param) in enumerate(INDEXES):
            df = load_results(index, ds, pattern)
            df["space"] = df["space"].map(space_name)
            if i:
                print("    \\midrule")
            print(f"    \\multicolumn{{{len(spaces) + 2}}}{{l}}{{\\emph{{{label}}}, {param}}} \\\\")
            for config in sorted(df[col].unique()):
                at_budget, largest = [], []
                for space in spaces:
                    curve = df[(df[col] == config) & (df["space"] == space)]
                    recall = recall_at_budget(curve, BUDGETS[ds])
                    at_budget.append("---" if recall is None else pct(recall))
                    largest.append(f"{{\\footnotesize {pct(curve['recall@10'].max())}}}")
                print(f"          & {config_label(index, int(config))} & " + " & ".join(at_budget) + " \\\\")
                print("          & & " + " & ".join(largest) + " \\\\")


if __name__ == "__main__":
    main()
