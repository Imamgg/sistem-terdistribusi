import argparse, pandas as pd, matplotlib.pyplot as plt
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--csv", type=str, default="bench.csv")
parser.add_argument("--out", type=str, default="speedup.png")
parser.add_argument(
    "--show", action="store_true", help="Show plot in addition to saving"
)
args = parser.parse_args()

try:
    df = pd.read_csv(args.csv)
    print(f"Loaded benchmark data from {args.csv}")
    print(f"Data shape: {df.shape}")
    print("\nData preview:")
    print(df.head())

except Exception as e:
    print(f"Error reading {args.csv}: {e}")
    exit(1)

# Calculate speedup and efficiency
try:
    base_time = df[df["procs"] == 1]["seconds"].mean()
    print(f"\nBaseline (1 process) average time: {base_time:.2f} seconds")

    sp = df.groupby("procs")["seconds"].agg(["mean", "std"]).reset_index()
    sp["speedup"] = base_time / sp["mean"]
    sp["efficiency"] = sp["speedup"] / sp["procs"]

    print("\nSpeedup Analysis:")
    print(sp.round(3))

    # Create the plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Speedup plot
    ax1.plot(
        sp["procs"],
        sp["speedup"],
        marker="o",
        linewidth=2,
        markersize=8,
        label="Actual Speedup",
    )
    ax1.plot(sp["procs"], sp["procs"], linestyle="--", alpha=0.7, label="Ideal Speedup")
    ax1.set_xlabel("Number of Processes")
    ax1.set_ylabel("Speedup")
    ax1.set_title("Speedup vs Number of Processes")
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim(0, max(sp["procs"]) + 1)
    ax1.set_ylim(0, max(max(sp["speedup"]), max(sp["procs"])) * 1.1)

    # Add speedup values as text
    for _, row in sp.iterrows():
        ax1.annotate(
            f'{row["speedup"]:.2f}',
            (row["procs"], row["speedup"]),
            textcoords="offset points",
            xytext=(0, 10),
            ha="center",
        )

    # Efficiency plot
    ax2.plot(
        sp["procs"],
        sp["efficiency"],
        marker="s",
        linewidth=2,
        markersize=8,
        color="orange",
        label="Efficiency",
    )
    ax2.axhline(
        y=1.0, color="gray", linestyle="--", alpha=0.7, label="Perfect Efficiency"
    )
    ax2.set_xlabel("Number of Processes")
    ax2.set_ylabel("Efficiency")
    ax2.set_title("Parallel Efficiency vs Number of Processes")
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim(0, max(sp["procs"]) + 1)
    ax2.set_ylim(0, 1.1)

    # Add efficiency values as text
    for _, row in sp.iterrows():
        ax2.annotate(
            f'{row["efficiency"]:.2f}',
            (row["procs"], row["efficiency"]),
            textcoords="offset points",
            xytext=(0, 10),
            ha="center",
        )

    plt.tight_layout()
    plt.savefig(args.out, dpi=300, bbox_inches="tight")
    print(f"\nPlot saved to {args.out}")

    if args.show:
        plt.show()

    # Additional analysis
    print(f"\nPerformance Analysis:")
    print(
        f"Maximum speedup achieved: {sp['speedup'].max():.2f}x with {sp.loc[sp['speedup'].idxmax(), 'procs']} processes"
    )
    print(
        f"Best efficiency: {sp['efficiency'].max():.2f} with {sp.loc[sp['efficiency'].idxmax(), 'procs']} processes"
    )

    # Calculate parallel scaling
    if len(sp) > 1:
        print(
            f"Parallel scaling factor: {sp['speedup'].iloc[-1]/sp['procs'].iloc[-1]:.2f}"
        )

except Exception as e:
    print(f"Error processing data: {e}")
    import traceback

    traceback.print_exc()
