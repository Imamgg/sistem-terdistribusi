#!/usr/bin/env python3
"""
Parallel K-Means Clustering dengan MPI - Main Entry Point
Proyek Sistem Terdistribusi 2025-2026

Usage:
    python main.py --help                    # Show help
    python main.py demo                      # Run complete demo
    python main.py dataset                   # Generate dataset only
    python main.py kmeans                    # Single K-Means run
    python main.py benchmark                 # Run performance benchmark
    python main.py monte-carlo               # Bonus Monte Carlo π
"""

import argparse
import subprocess
import sys
import os
from pathlib import Path


def run_command(cmd, description):
    """Execute command with proper error handling"""
    print(f"\n{'='*60}")
    print(f"📌 {description}")
    print(f"🔧 Command: {' '.join(cmd)}")
    print(f"{'='*60}")

    try:
        result = subprocess.run(cmd, check=True, text=True, capture_output=False)
        print(f"✅ {description} - COMPLETED SUCCESSFULLY")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ {description} - FAILED with return code {e.returncode}")
        return False
    except Exception as e:
        print(f"❌ {description} - ERROR: {e}")
        return False


def check_requirements():
    """Check if required packages are installed"""
    print("🔍 Checking requirements...")

    try:
        import numpy

        print(f"✅ numpy: {numpy.__version__}")
    except ImportError:
        print("❌ numpy not installed. Run: pip install numpy")
        return False

    try:
        from mpi4py import MPI

        print(f"✅ mpi4py: {MPI.Get_version()}")
    except ImportError:
        print("❌ mpi4py not installed. Run: pip install mpi4py")
        return False

    try:
        import pandas

        print(f"✅ pandas: {pandas.__version__}")
    except ImportError:
        print("❌ pandas not installed. Run: pip install pandas")
        return False

    try:
        import matplotlib

        print(f"✅ matplotlib: {matplotlib.__version__}")
    except ImportError:
        print("❌ matplotlib not installed. Run: pip install matplotlib")
        return False

    # Check MPI executable
    try:
        mpi_cmd = "mpiexec" if os.name == "nt" else "mpirun"
        result = subprocess.run([mpi_cmd, "--version"], capture_output=True, text=True)
        print(f"✅ MPI executable: {mpi_cmd} found")
    except FileNotFoundError:
        print(f"❌ MPI executable not found. Install MPI implementation.")
        return False

    return True


def run_demo():
    """Run complete demonstration"""
    print("🎯 Starting Parallel K-Means Clustering Demo")

    if not check_requirements():
        print("❌ Requirements check failed. Please install missing packages.")
        return False

    # Step 1: Generate dataset
    success = run_command(
        [
            "python",
            "dataset_gen.py",
            "--out",
            "demo_data.npy",
            "--n",
            "100000",
            "--d",
            "8",
            "--seed",
            "42",
        ],
        "Generating synthetic dataset (100k × 8)",
    )

    if not success:
        return False

    # Step 2: Single K-Means run
    mpi_cmd = "mpiexec" if os.name == "nt" else "mpirun"
    success = run_command(
        [
            mpi_cmd,
            "-n",
            "4",
            "python",
            "kmeans_mpi.py",
            "--data",
            "demo_data.npy",
            "--k",
            "5",
            "--max-iters",
            "20",
            "--save-centroids",
            "demo_centroids.npy",
        ],
        "Running K-Means with 4 processes",
    )

    if not success:
        return False

    # Step 3: Benchmark
    success = run_command(
        [
            "python",
            "benchmark.py",
            "--data",
            "demo_data.npy",
            "--k",
            "5",
            "--procs",
            "1",
            "2",
            "4",
            "--repeat",
            "2",
            "--out",
            "demo_bench.csv",
        ],
        "Running benchmark (1,2,4 processes)",
    )

    if not success:
        return False

    # Step 4: Plot results
    success = run_command(
        [
            "python",
            "plot_speedup.py",
            "--csv",
            "demo_bench.csv",
            "--out",
            "demo_speedup.png",
        ],
        "Generating speedup plot",
    )

    if success:
        print(f"\n🎉 DEMO COMPLETED SUCCESSFULLY!")
        print(f"📁 Generated files:")
        print(f"   - demo_data.npy (dataset)")
        print(f"   - demo_centroids.npy (final centroids)")
        print(f"   - demo_bench.csv (benchmark results)")
        print(f"   - demo_speedup.png (speedup visualization)")

    return success


def main():
    parser = argparse.ArgumentParser(
        description="Parallel K-Means Clustering dengan MPI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py demo                    # Run complete demonstration
  python main.py dataset --n 200000     # Generate 200k dataset  
  python main.py kmeans --k 6           # Run K-Means with K=6
  python main.py benchmark --procs 1 2 4 8  # Benchmark multiple processes
  python main.py monte-carlo --total 50000000  # Monte Carlo π estimation

For detailed options, use: python main.py <command> --help
        """,
    )

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Demo command
    demo_parser = subparsers.add_parser("demo", help="Run complete demo")

    # Dataset generation
    dataset_parser = subparsers.add_parser("dataset", help="Generate synthetic dataset")
    dataset_parser.add_argument(
        "--n", type=int, default=120000, help="Number of samples"
    )
    dataset_parser.add_argument("--d", type=int, default=10, help="Dimensions")
    dataset_parser.add_argument("--out", default="data.npy", help="Output file")
    dataset_parser.add_argument("--seed", type=int, default=42, help="Random seed")

    # K-Means execution
    kmeans_parser = subparsers.add_parser("kmeans", help="Run K-Means clustering")
    kmeans_parser.add_argument("--data", default="data.npy", help="Dataset file")
    kmeans_parser.add_argument("--k", type=int, default=5, help="Number of clusters")
    kmeans_parser.add_argument(
        "--procs", "-n", type=int, default=4, help="Number of MPI processes"
    )
    kmeans_parser.add_argument(
        "--max-iters", type=int, default=20, help="Maximum iterations"
    )

    # Benchmark
    benchmark_parser = subparsers.add_parser(
        "benchmark", help="Run performance benchmark"
    )
    benchmark_parser.add_argument("--data", default="data.npy", help="Dataset file")
    benchmark_parser.add_argument("--k", type=int, default=6, help="Number of clusters")
    benchmark_parser.add_argument(
        "--procs",
        type=int,
        nargs="+",
        default=[1, 2, 4, 8],
        help="Process counts to test",
    )
    benchmark_parser.add_argument(
        "--repeat", type=int, default=3, help="Repetitions per configuration"
    )

    # Monte Carlo
    mc_parser = subparsers.add_parser("monte-carlo", help="Monte Carlo π estimation")
    mc_parser.add_argument(
        "--total", type=int, default=50_000_000, help="Total random points"
    )
    mc_parser.add_argument(
        "--procs", "-n", type=int, default=8, help="Number of MPI processes"
    )

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        return

    print("🚀 Parallel K-Means Clustering with MPI")
    print("📚 Sistem Terdistribusi Project 2025-2026")
    print("=" * 60)

    if args.command == "demo":
        run_demo()

    elif args.command == "dataset":
        run_command(
            [
                "python",
                "dataset_gen.py",
                "--out",
                args.out,
                "--n",
                str(args.n),
                "--d",
                str(args.d),
                "--seed",
                str(args.seed),
            ],
            f"Generating dataset ({args.n} × {args.d})",
        )

    elif args.command == "kmeans":
        mpi_cmd = "mpiexec" if os.name == "nt" else "mpirun"
        run_command(
            [
                mpi_cmd,
                "-n",
                str(args.procs),
                "python",
                "kmeans_mpi.py",
                "--data",
                args.data,
                "--k",
                str(args.k),
                "--max-iters",
                str(args.max_iters),
            ],
            f"K-Means clustering (K={args.k}, {args.procs} processes)",
        )

    elif args.command == "benchmark":
        cmd = [
            "python",
            "benchmark.py",
            "--data",
            args.data,
            "--k",
            str(args.k),
            "--repeat",
            str(args.repeat),
            "--procs",
        ] + [str(p) for p in args.procs]

        run_command(cmd, f"Benchmarking processes: {args.procs}")

    elif args.command == "monte-carlo":
        mpi_cmd = "mpiexec" if os.name == "nt" else "mpirun"
        run_command(
            [
                mpi_cmd,
                "-n",
                str(args.procs),
                "python",
                "mc_pi_mpi.py",
                "--total",
                str(args.total),
            ],
            f"Monte Carlo π estimation ({args.total:,} points, {args.procs} processes)",
        )


if __name__ == "__main__":
    main()
