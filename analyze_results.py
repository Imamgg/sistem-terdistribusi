#!/usr/bin/env python3
"""
Advanced analysis untuk hasil benchmark K-Means paralel
Menghasilkan laporan komprehensif dengan visualisasi
"""

import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import sys


def load_benchmark_data(csv_file):
    """Load dan validate benchmark data"""
    try:
        df = pd.read_csv(csv_file)
        print(f"[DATA] Loaded {len(df)} data points from {csv_file}")

        required_cols = ["procs", "trial", "seconds"]
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            raise ValueError(f"Missing columns: {missing_cols}")

        return df

    except Exception as e:
        print(f"❌ Error loading {csv_file}: {e}")
        return None


def calculate_metrics(df):
    """Calculate speedup, efficiency, dan statistik lainnya"""

    # Basic statistics per process count
    stats = (
        df.groupby("procs")["seconds"]
        .agg(["mean", "std", "min", "max", "count"])
        .round(4)
    )

    # Baseline (single process)
    baseline_procs = df["procs"].min()
    baseline_time = df[df["procs"] == baseline_procs]["seconds"].mean()

    print(f"[STATS] Baseline ({baseline_procs} process): {baseline_time:.2f} seconds")

    # Calculate speedup and efficiency
    stats["speedup"] = baseline_time / stats["mean"]
    stats["efficiency"] = stats["speedup"] / stats.index
    stats["parallel_fraction"] = (stats["speedup"] - 1) / (stats.index - 1)

    # Theoretical speedup (Amdahl's law approximation)
    # Estimate serial fraction from 2-process efficiency
    if len(stats) >= 2:
        two_proc_efficiency = stats.loc[sorted(stats.index)[1], "efficiency"]
        serial_fraction = (2 - 2 * two_proc_efficiency) / (2 * two_proc_efficiency - 1)
        serial_fraction = max(0, min(1, serial_fraction))  # Clamp to [0,1]

        stats["theoretical_speedup"] = 1 / (
            serial_fraction + (1 - serial_fraction) / stats.index
        )
        stats["serial_fraction_est"] = serial_fraction

        print(f"[CALC] Estimated serial fraction: {serial_fraction:.3f}")

    return stats


def create_comprehensive_plots(stats, output_prefix="analysis"):
    """Generate multiple visualization plots"""

    # Set style
    plt.style.use("seaborn-v0_8")
    sns.set_palette("husl")

    # Create figure with subplots
    fig = plt.figure(figsize=(16, 12))

    # 1. Speedup comparison
    ax1 = plt.subplot(2, 3, 1)
    ax1.plot(
        stats.index, stats["speedup"], "o-", linewidth=2, markersize=8, label="Actual"
    )
    ax1.plot(stats.index, stats.index, "--", alpha=0.7, label="Ideal (Linear)")

    if "theoretical_speedup" in stats.columns:
        ax1.plot(
            stats.index,
            stats["theoretical_speedup"],
            ":",
            alpha=0.8,
            label="Amdahl's Law",
        )

    ax1.set_xlabel("Number of Processes")
    ax1.set_ylabel("Speedup")
    ax1.set_title("Speedup Analysis")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Add speedup annotations
    for idx, row in stats.iterrows():
        ax1.annotate(
            f'{row["speedup"]:.1f}×',
            (idx, row["speedup"]),
            textcoords="offset points",
            xytext=(0, 10),
            ha="center",
            fontsize=9,
        )

    # 2. Efficiency
    ax2 = plt.subplot(2, 3, 2)
    ax2.plot(
        stats.index,
        stats["efficiency"],
        "s-",
        linewidth=2,
        markersize=8,
        color="orange",
    )
    ax2.axhline(y=1.0, color="gray", linestyle="--", alpha=0.7)
    ax2.set_xlabel("Number of Processes")
    ax2.set_ylabel("Efficiency")
    ax2.set_title("Parallel Efficiency")
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim(0, 1.1)

    # Add efficiency annotations
    for idx, row in stats.iterrows():
        ax2.annotate(
            f'{row["efficiency"]:.2f}',
            (idx, row["efficiency"]),
            textcoords="offset points",
            xytext=(0, 10),
            ha="center",
            fontsize=9,
        )

    # 3. Execution time
    ax3 = plt.subplot(2, 3, 3)
    ax3.errorbar(
        stats.index,
        stats["mean"],
        yerr=stats["std"],
        fmt="d-",
        linewidth=2,
        markersize=8,
        capsize=5,
        color="red",
    )
    ax3.set_xlabel("Number of Processes")
    ax3.set_ylabel("Execution Time (seconds)")
    ax3.set_title("Mean Execution Time ± Std Dev")
    ax3.grid(True, alpha=0.3)

    # 4. Performance scaling
    ax4 = plt.subplot(2, 3, 4)
    throughput = 1 / stats["mean"] * stats.index  # Relative throughput
    ax4.plot(stats.index, throughput, "^-", linewidth=2, markersize=8, color="green")
    ax4.set_xlabel("Number of Processes")
    ax4.set_ylabel("Relative Throughput")
    ax4.set_title("Throughput Scaling")
    ax4.grid(True, alpha=0.3)

    # 5. Cost-effectiveness (speedup per process)
    ax5 = plt.subplot(2, 3, 5)
    cost_eff = stats["speedup"] / stats.index
    ax5.plot(stats.index, cost_eff, "v-", linewidth=2, markersize=8, color="purple")
    ax5.set_xlabel("Number of Processes")
    ax5.set_ylabel("Speedup per Process")
    ax5.set_title("Cost-Effectiveness")
    ax5.grid(True, alpha=0.3)

    # 6. Scalability metrics
    ax6 = plt.subplot(2, 3, 6)

    # Karp-Flatt metric (if possible)
    if len(stats) >= 2:
        kf_metric = (1 / stats["speedup"] - 1 / stats.index) / (1 - 1 / stats.index)
        ax6.plot(
            stats.index,
            kf_metric,
            "h-",
            linewidth=2,
            markersize=8,
            color="brown",
            label="Karp-Flatt",
        )
        ax6.set_ylabel("Karp-Flatt Metric")
        ax6.legend()

    ax6.set_xlabel("Number of Processes")
    ax6.set_title("Scalability Metrics")
    ax6.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f"{output_prefix}_comprehensive.png", dpi=300, bbox_inches="tight")
    print(f"[SAVE] Saved comprehensive analysis: {output_prefix}_comprehensive.png")

    return fig


def generate_report(stats, df, output_file="performance_report.txt"):
    """Generate detailed text report"""

    with open(output_file, "w") as f:
        f.write("PARALLEL K-MEANS PERFORMANCE ANALYSIS REPORT\n")
        f.write("=" * 50 + "\n\n")

        # Executive Summary
        f.write("EXECUTIVE SUMMARY\n")
        f.write("-" * 20 + "\n")
        f.write(f"Dataset size: Processed by {df['procs'].max()} processes maximum\n")
        f.write(
            f"Total experiments: {len(df)} runs across {df['procs'].nunique()} configurations\n"
        )
        f.write(
            f"Best speedup: {stats['speedup'].max():.2f}× with {stats['speedup'].idxmax()} processes\n"
        )
        f.write(
            f"Best efficiency: {stats['efficiency'].max():.2f} with {stats['efficiency'].idxmax()} processes\n"
        )
        f.write(
            f"Performance range: {stats['mean'].min():.1f}s - {stats['mean'].max():.1f}s\n\n"
        )

        # Detailed Statistics
        f.write("DETAILED PERFORMANCE STATISTICS\n")
        f.write("-" * 35 + "\n")
        f.write(stats.to_string())
        f.write("\n\n")

        # Analysis
        f.write("PERFORMANCE ANALYSIS\n")
        f.write("-" * 20 + "\n")

        # Scalability assessment
        max_speedup = stats["speedup"].max()
        max_procs = stats.index.max()
        parallel_efficiency = max_speedup / max_procs

        if parallel_efficiency > 0.8:
            scaling_assessment = "Excellent"
        elif parallel_efficiency > 0.6:
            scaling_assessment = "Good"
        elif parallel_efficiency > 0.4:
            scaling_assessment = "Fair"
        else:
            scaling_assessment = "Poor"

        f.write(f"Parallel scaling assessment: {scaling_assessment}\n")
        f.write(f"Overall parallel efficiency: {parallel_efficiency:.3f}\n")

        # Sweet spot analysis
        # Find process count with best efficiency/cost ratio
        cost_benefit = stats["speedup"] / stats.index
        optimal_procs = cost_benefit.idxmax()
        f.write(f"Optimal process count (cost-benefit): {optimal_procs} processes\n")

        # Diminishing returns analysis
        speedup_gains = stats["speedup"].diff()
        if len(speedup_gains) > 1:
            diminishing_point = speedup_gains[
                speedup_gains < speedup_gains.iloc[1] * 0.5
            ].index
            if len(diminishing_point) > 0:
                f.write(
                    f"Diminishing returns start at: ~{diminishing_point[0]} processes\n"
                )

        f.write("\nRECOMMENDATIONS\n")
        f.write("-" * 15 + "\n")

        if parallel_efficiency > 0.7:
            f.write(
                "• Excellent parallelization! Consider testing with more processes.\n"
            )
        else:
            f.write(
                "• Parallelization has room for improvement. Check for bottlenecks.\n"
            )

        f.write(
            f"• For production use, consider {optimal_procs} processes for best cost-efficiency.\n"
        )

        if "std" in stats.columns and stats["std"].max() > stats["mean"].max() * 0.1:
            f.write(
                "• High variance detected in some measurements. Consider more repetitions.\n"
            )

        # Technical notes
        f.write("\nTECHNICAL NOTES\n")
        f.write("-" * 15 + "\n")
        f.write(
            "• Speedup = T1 / Tp (where T1 = sequential time, Tp = parallel time)\n"
        )
        f.write("• Efficiency = Speedup / Number_of_Processes\n")
        f.write("• Perfect efficiency = 1.0 (100% utilization)\n")
        f.write("• Karp-Flatt metric estimates serial fraction of algorithm\n")

    print(f"[REPORT] Generated performance report: {output_file}")


def main():
    parser = argparse.ArgumentParser(
        description="Advanced analysis of K-Means benchmark results"
    )
    parser.add_argument("--csv", required=True, help="Benchmark CSV file")
    parser.add_argument(
        "--output", default="analysis", help="Output prefix for generated files"
    )
    parser.add_argument("--show", action="store_true", help="Show plots interactively")
    args = parser.parse_args()

    print("[ANALYSIS] Advanced K-Means Performance Analysis")
    print("=" * 40)

    # Load data
    df = load_benchmark_data(args.csv)
    if df is None:
        return 1

    # Calculate metrics
    stats = calculate_metrics(df)
    print(f"\n[STATS] Performance Statistics:")
    print(stats.round(3))

    # Create plots
    fig = create_comprehensive_plots(stats, args.output)

    # Generate report
    generate_report(stats, df, f"{args.output}_report.txt")

    # Show plots if requested
    if args.show:
        plt.show()

    print(f"\n[SUCCESS] Analysis complete! Generated files:")
    print(f"   • {args.output}_comprehensive.png")
    print(f"   • {args.output}_report.txt")

    return 0


if __name__ == "__main__":
    sys.exit(main())
