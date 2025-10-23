#!/usr/bin/env python3
"""
Demo lengkap untuk Parallel K-Means Clustering
Menunjukkan seluruh workflow dari dataset generation hingga analysis
"""

import subprocess
import sys
import time
import os
from pathlib import Path


def run_step(step_name, command, description):
    """Execute a step with timing and error handling"""
    print(f"\n{'='*60}")
    print(f"📌 STEP: {step_name}")
    print(f"📋 {description}")
    print(f"🔧 Command: {' '.join(command)}")
    print(f"{'='*60}")

    start_time = time.time()

    try:
        result = subprocess.run(command, check=True, text=True)
        elapsed = time.time() - start_time
        print(f"✅ {step_name} - SUCCESS ({elapsed:.1f}s)")
        return True

    except subprocess.CalledProcessError as e:
        elapsed = time.time() - start_time
        print(f"❌ {step_name} - FAILED ({elapsed:.1f}s)")
        print(f"   Return code: {e.returncode}")
        return False

    except Exception as e:
        elapsed = time.time() - start_time
        print(f"❌ {step_name} - ERROR ({elapsed:.1f}s): {e}")
        return False


def main():
    print("🎯 DEMO: Parallel K-Means Clustering with MPI")
    print("📚 Sistem Terdistribusi - Complete Workflow Demo")
    print("⏰ Started at:", time.strftime("%Y-%m-%d %H:%M:%S"))

    demo_config = {
        "dataset_size": 80000,
        "dimensions": 8,
        "clusters": 5,
        "max_iters": 25,
        "process_counts": [1, 2, 4],
        "repeats": 2,
        "seed": 42,
    }

    print(f"\n📋 Demo Configuration:")
    for key, value in demo_config.items():
        print(f"   {key}: {value}")

    # Determine MPI command based on OS
    mpi_cmd = "mpiexec" if os.name == "nt" else "mpirun"

    success_count = 0
    total_steps = 6

    # Step 1: Test installation
    if run_step(
        "1. Installation Test",
        [sys.executable, "test_installation.py"],
        "Testing MPI installation and Python packages",
    ):
        success_count += 1
    else:
        print("⚠️  Installation test failed. Demo may not work properly.")

    # Step 2: Generate dataset
    if run_step(
        "2. Dataset Generation",
        [
            sys.executable,
            "dataset_gen.py",
            "--out",
            "demo_dataset.npy",
            "--n",
            str(demo_config["dataset_size"]),
            "--d",
            str(demo_config["dimensions"]),
            "--seed",
            str(demo_config["seed"]),
        ],
        f"Generating synthetic dataset ({demo_config['dataset_size']} × {demo_config['dimensions']})",
    ):
        success_count += 1

    # Step 3: Single K-Means run (4 processes)
    if run_step(
        "3. Single K-Means Run",
        [
            mpi_cmd,
            "-n",
            "4",
            sys.executable,
            "kmeans_mpi.py",
            "--data",
            "demo_dataset.npy",
            "--k",
            str(demo_config["clusters"]),
            "--max-iters",
            str(demo_config["max_iters"]),
            "--save-centroids",
            "demo_centroids.npy",
        ],
        f"Running K-Means with 4 processes (K={demo_config['clusters']})",
    ):
        success_count += 1

    # Step 4: Performance benchmark
    if run_step(
        "4. Performance Benchmark",
        [
            sys.executable,
            "benchmark.py",
            "--data",
            "demo_dataset.npy",
            "--k",
            str(demo_config["clusters"]),
            "--procs",
        ]
        + [str(p) for p in demo_config["process_counts"]]
        + ["--repeat", str(demo_config["repeats"]), "--out", "demo_benchmark.csv"],
        f"Benchmarking with processes: {demo_config['process_counts']}",
    ):
        success_count += 1

    # Step 5: Speedup visualization
    if run_step(
        "5. Speedup Analysis",
        [
            sys.executable,
            "plot_speedup.py",
            "--csv",
            "demo_benchmark.csv",
            "--out",
            "demo_speedup.png",
        ],
        "Generating speedup and efficiency plots",
    ):
        success_count += 1

    # Step 6: Advanced analysis
    if run_step(
        "6. Advanced Analysis",
        [
            sys.executable,
            "analyze_results.py",
            "--csv",
            "demo_benchmark.csv",
            "--output",
            "demo_analysis",
        ],
        "Generating comprehensive performance analysis",
    ):
        success_count += 1

    # Bonus: Monte Carlo π (if time permits)
    print(f"\n🎲 BONUS: Monte Carlo π Estimation")
    if run_step(
        "Bonus. Monte Carlo π",
        [mpi_cmd, "-n", "4", sys.executable, "mc_pi_mpi.py", "--total", "10000000"],
        "Estimating π with 10M random points using 4 processes",
    ):
        print("🎉 Bonus completed!")

    # Final summary
    print(f"\n{'='*60}")
    print(f"📊 DEMO SUMMARY")
    print(f"{'='*60}")
    print(f"✅ Successful steps: {success_count}/{total_steps}")
    print(f"⏰ Completed at: {time.strftime('%Y-%m-%d %H:%M:%S')}")

    # List generated files
    generated_files = [
        "demo_dataset.npy",
        "demo_centroids.npy",
        "labels_sample.npy",
        "demo_benchmark.csv",
        "demo_speedup.png",
        "demo_analysis_comprehensive.png",
        "demo_analysis_report.txt",
    ]

    existing_files = [f for f in generated_files if Path(f).exists()]

    print(f"\n📁 Generated files ({len(existing_files)} of {len(generated_files)}):")
    for file in existing_files:
        size = Path(file).stat().st_size
        print(f"   ✅ {file} ({size:,} bytes)")

    missing_files = set(generated_files) - set(existing_files)
    if missing_files:
        print(f"\n⚠️  Missing files:")
        for file in missing_files:
            print(f"   ❌ {file}")

    # Performance summary (if benchmark exists)
    if "demo_benchmark.csv" in existing_files:
        try:
            import pandas as pd

            df = pd.read_csv("demo_benchmark.csv")

            if len(df) > 0:
                baseline = df[df["procs"] == 1]["seconds"].mean()
                best_time = df["seconds"].min()
                max_procs = df["procs"].max()
                max_speedup = baseline / df[df["procs"] == max_procs]["seconds"].mean()

                print(f"\n🏎️  Performance Highlights:")
                print(
                    f"   📈 Best speedup: {max_speedup:.2f}× with {max_procs} processes"
                )
                print(
                    f"   ⚡ Fastest time: {best_time:.2f}s vs {baseline:.2f}s baseline"
                )
                print(
                    f"   📊 Efficiency: {max_speedup/max_procs:.2f} ({max_speedup/max_procs*100:.1f}%)"
                )
        except:
            pass

    # Next steps
    print(f"\n🚀 Next Steps:")
    print(f"   1. Examine results: open demo_analysis_report.txt")
    print(f"   2. View plots: demo_speedup.png, demo_analysis_comprehensive.png")
    print(f"   3. Experiment: python main.py --help")
    print(f"   4. Scale up: test with larger datasets and more processes")

    # Organize files to results directory
    organize_demo_files()

    if success_count == total_steps:
        print(f"\n🎉 DEMO COMPLETED SUCCESSFULLY!")
        return 0
    else:
        print(f"\n⚠️  Demo completed with {total_steps - success_count} failures.")
        return 1


def organize_demo_files():
    """Organize demo files to results directory"""
    print(f"\n📂 Organizing demo files...")

    try:
        import configparser

        config = configparser.ConfigParser()
        config.read("config.ini")
        results_dir = config.get("Files", "results_dir", fallback="results/")
        results_dir = results_dir.rstrip("/")
    except Exception:
        results_dir = "results"

    # Create results directory structure
    import shutil

    folders = [
        results_dir,
        f"{results_dir}/demos",
        f"{results_dir}/demos/datasets",
        f"{results_dir}/demos/plots",
        f"{results_dir}/demos/reports",
    ]

    for folder in folders:
        Path(folder).mkdir(parents=True, exist_ok=True)

    # Move demo files
    demo_files = {
        "demo_dataset.npy": f"{results_dir}/demos/datasets",
        "demo_centroids.npy": f"{results_dir}/demos/datasets",
        "labels_sample.npy": f"{results_dir}/demos/datasets",
        "demo_benchmark.csv": f"{results_dir}/demos",
        "demo_speedup.png": f"{results_dir}/demos/plots",
        "demo_analysis_comprehensive.png": f"{results_dir}/demos/plots",
        "demo_analysis_report.txt": f"{results_dir}/demos/reports",
    }

    moved_count = 0
    for file, dest_dir in demo_files.items():
        if Path(file).exists():
            dest_path = Path(dest_dir) / file
            try:
                if dest_path.exists():
                    dest_path.unlink()  # Remove existing file
                shutil.move(file, str(dest_path))
                moved_count += 1
                print(f"   📁 Moved: {file} -> {dest_path}")
            except Exception as e:
                print(f"   ⚠️  Failed to move {file}: {e}")

    if moved_count > 0:
        print(f"✅ Organized {moved_count} demo files into {results_dir}/demos/")
    else:
        print(f"ℹ️  No demo files found to organize")


if __name__ == "__main__":
    sys.exit(main())
