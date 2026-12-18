"""Generate execution time and speedup charts from improved_sorting_results.csv."""

import csv
import math
from pathlib import Path
import matplotlib.pyplot as plt


def load_results(csv_path: Path):
    """Load benchmark CSV columns into lists for plotting."""
    labels = []
    cpu_ms = []
    bitonic_total_ms = []
    thrust_total_ms = []
    bitonic_speedup = []
    thrust_speedup = []

    with csv_path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            n = int(row["Array_Size"])
            power = int(round(math.log2(n)))
            labels.append(f"2^{power}")
            cpu_ms.append(float(row["CPU_Avg_ms"]))
            bitonic_total_ms.append(float(row["Bitonic_Total_Avg_ms"]))
            thrust_total_ms.append(float(row["Thrust_Total_Avg_ms"]))
            bitonic_speedup.append(float(row["Bitonic_Speedup"]))
            thrust_speedup.append(float(row["Thrust_Speedup"]))

    return labels, cpu_ms, bitonic_total_ms, thrust_total_ms, bitonic_speedup, thrust_speedup


def plot_charts(csv_path: Path, output_path: Path):
    """Render side-by-side execution time (log scale) and speedup charts."""
    labels, cpu_ms, bitonic_ms, thrust_ms, bitonic_sp, thrust_sp = load_results(csv_path)
    x = list(range(len(labels)))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.0), dpi=150)

    ax1.plot(x, cpu_ms, marker="o", label="CPU std::sort")
    ax1.plot(x, bitonic_ms, marker="s", label="GPU Bitonic (total)")
    ax1.plot(x, thrust_ms, marker="^", label="GPU Thrust (total)")
    ax1.set_yscale("log")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=25)
    ax1.set_xlabel("Array size")
    ax1.set_ylabel("Time (ms, log scale)")
    ax1.set_title("Sorting time (improved benchmark)")
    ax1.grid(True, which="both", linestyle="-", alpha=0.3)
    ax1.legend()

    ax2.plot(x, bitonic_sp, marker="s", label="Bitonic speedup")
    ax2.plot(x, thrust_sp, marker="^", label="Thrust speedup")
    ax2.axhline(1.0, color="gray", linestyle="--", linewidth=1.0)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=25)
    ax2.set_xlabel("Array size")
    ax2.set_ylabel("Speedup over CPU (x)")
    ax2.set_title("Speedup = CPU time / GPU total time")
    ax2.grid(True, linestyle="-", alpha=0.3)
    ax2.legend()

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)


if __name__ == "__main__":
    repo_root = Path(__file__).resolve().parent.parent
    csv_file = repo_root / "results" / "improved_sorting_results.csv"
    chart_file = repo_root / "assets" / "charts" / "speedup_chart.png"
    plot_charts(csv_file, chart_file)
    print(f"Saved chart to {chart_file}")
