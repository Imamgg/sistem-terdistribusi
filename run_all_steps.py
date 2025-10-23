#!/usr/bin/env python3
"""
Script All-in-One untuk Parallel K-Means Clustering dengan MPI
Menjalankan semua step dari awal hingga akhir secara otomatis

Author: Sistem Terdistribusi Project 2025-2026
Usage: python run_all_steps.py [--config CONFIG_FILE]
"""

import subprocess
import sys
import time
import os
import json
from pathlib import Path
import argparse
from datetime import datetime


class Colors:
    """ANSI color codes untuk output yang lebih menarik"""

    HEADER = "\033[95m"
    BLUE = "\033[94m"
    CYAN = "\033[96m"
    GREEN = "\033[92m"
    YELLOW = "\033[93m"
    RED = "\033[91m"
    BOLD = "\033[1m"
    UNDERLINE = "\033[4m"
    END = "\033[0m"


class StepRunner:
    def __init__(self, config):
        self.config = config
        self.success_count = 0
        self.total_steps = 0
        self.start_time = time.time()
        self.step_times = {}
        self.failed_steps = []

        # Detect OS and MPI command
        self.is_windows = os.name == "nt"
        self.mpi_cmd = "mpiexec" if self.is_windows else "mpirun"
        self.python_cmd = "python"

        # Setup results directory
        self.setup_results_directory()

        print(f"{Colors.HEADER}{Colors.BOLD}")
        print("=" * 70)
        print("🚀 PARALLEL K-MEANS CLUSTERING - ALL STEPS AUTOMATION")
        print("📚 Sistem Terdistribusi Project 2025-2026")
        print("=" * 70)
        print(f"{Colors.END}")

        print(f"{Colors.CYAN}🖥️  Platform: {sys.platform}")
        print(f"🐍 Python: {sys.version.split()[0]}")
        print(f"📁 Working Directory: {os.getcwd()}")
        print(f"⏰ Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"🔧 MPI Command: {self.mpi_cmd}{Colors.END}\n")

    def setup_results_directory(self):
        """Setup results directory structure"""
        try:
            import configparser

            config = configparser.ConfigParser()
            config.read("config.ini")
            results_dir = config.get("Files", "results_dir", fallback="results/")
            results_dir = results_dir.rstrip("/")
        except Exception:
            results_dir = "results"

        # Create results directory structure
        folders = [
            results_dir,
            f"{results_dir}/datasets",
            f"{results_dir}/benchmarks",
            f"{results_dir}/plots",
            f"{results_dir}/reports",
            f"{results_dir}/centroids",
        ]

        for folder in folders:
            Path(folder).mkdir(parents=True, exist_ok=True)

        self.results_dir = results_dir
        print(f"{Colors.GREEN}📁 Results directory ready: {results_dir}/{Colors.END}")

    def print_step_header(self, step_num, title, description):
        """Print formatted step header"""
        print(f"\n{Colors.YELLOW}{Colors.BOLD}")
        print("=" * 70)
        print(f"📌 STEP {step_num}: {title}")
        print(f"📋 {description}")
        print("=" * 70)
        print(f"{Colors.END}")

    def run_command(self, cmd, step_name, timeout=300):
        """Execute command with detailed logging"""
        cmd_str = " ".join(cmd) if isinstance(cmd, list) else cmd
        print(f"{Colors.BLUE}🔧 Command: {cmd_str}{Colors.END}")

        start_time = time.time()

        try:
            # Run command with real-time output
            process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                universal_newlines=True,
            )

            # Print output in real-time
            output_lines = []
            while True:
                output = process.stdout.readline()
                if output == "" and process.poll() is not None:
                    break
                if output:
                    print(f"   {output.strip()}")
                    output_lines.append(output.strip())

            elapsed = time.time() - start_time
            self.step_times[step_name] = elapsed

            if process.returncode == 0:
                print(
                    f"{Colors.GREEN}✅ {step_name} - SUCCESS ({elapsed:.1f}s){Colors.END}"
                )
                self.success_count += 1
                return True, output_lines
            else:
                print(
                    f"{Colors.RED}❌ {step_name} - FAILED (code: {process.returncode}, time: {elapsed:.1f}s){Colors.END}"
                )
                self.failed_steps.append(step_name)
                return False, output_lines

        except subprocess.TimeoutExpired:
            elapsed = time.time() - start_time
            print(f"{Colors.RED}❌ {step_name} - TIMEOUT after {timeout}s{Colors.END}")
            self.failed_steps.append(f"{step_name} (timeout)")
            return False, []

        except Exception as e:
            elapsed = time.time() - start_time
            print(
                f"{Colors.RED}❌ {step_name} - ERROR: {e} ({elapsed:.1f}s){Colors.END}"
            )
            self.failed_steps.append(f"{step_name} (error)")
            return False, []

    def step_1_installation_check(self):
        """Step 1: Check installation"""
        self.total_steps += 1
        self.print_step_header(
            1, "Installation Check", "Verifying MPI and Python packages"
        )

        success, output = self.run_command(
            [self.python_cmd, "test_installation.py"], "Installation Test"
        )

        return success

    def step_2_generate_datasets(self):
        """Step 2: Generate multiple datasets for testing"""
        self.total_steps += 1
        self.print_step_header(
            2, "Dataset Generation", "Creating synthetic datasets with different sizes"
        )

        datasets = self.config.get("datasets", [])
        all_success = True

        for i, dataset in enumerate(datasets):
            print(
                f"\n{Colors.CYAN}📊 Creating dataset {i+1}/{len(datasets)}: {dataset['name']}{Colors.END}"
            )

            success, output = self.run_command(
                [
                    self.python_cmd,
                    "dataset_gen.py",
                    "--out",
                    dataset["filename"],
                    "--n",
                    str(dataset["size"]),
                    "--d",
                    str(dataset["dimensions"]),
                    "--seed",
                    str(dataset.get("seed", 42)),
                ],
                f"Dataset-{dataset['name']}",
            )

            all_success &= success

            if success:
                print(
                    f"   ✅ Created: {dataset['filename']} ({dataset['size']} × {dataset['dimensions']})"
                )

        return all_success

    def step_3_single_runs(self):
        """Step 3: Single K-Means runs with different configurations"""
        self.total_steps += 1
        self.print_step_header(
            3, "Single K-Means Runs", "Testing individual configurations"
        )

        datasets = self.config.get("datasets", [])
        single_runs = self.config.get("single_runs", [])
        all_success = True

        for run in single_runs:
            dataset_name = run["dataset"]
            dataset_file = None

            # Find dataset file
            for ds in datasets:
                if ds["name"] == dataset_name:
                    dataset_file = ds["filename"]
                    break

            if not dataset_file:
                print(f"{Colors.RED}❌ Dataset {dataset_name} not found{Colors.END}")
                continue

            print(f"\n{Colors.CYAN}🎯 Running K-Means: {run['name']}{Colors.END}")

            success, output = self.run_command(
                [
                    self.mpi_cmd,
                    "-n",
                    str(run["processes"]),
                    self.python_cmd,
                    "kmeans_mpi.py",
                    "--data",
                    dataset_file,
                    "--k",
                    str(run["clusters"]),
                    "--max-iters",
                    str(run["max_iters"]),
                    "--save-centroids",
                    f"{run['name']}_centroids.npy",
                ],
                f"KMeans-{run['name']}",
            )

            all_success &= success

            if success:
                print(
                    f"   ✅ Completed: {run['name']} (K={run['clusters']}, P={run['processes']})"
                )

        return all_success

    def step_4_benchmarks(self):
        """Step 4: Performance benchmarks"""
        self.total_steps += 1
        self.print_step_header(
            4, "Performance Benchmarks", "Running multi-process performance tests"
        )

        benchmarks = self.config.get("benchmarks", [])
        all_success = True

        for bench in benchmarks:
            dataset_name = bench["dataset"]
            datasets = self.config.get("datasets", [])
            dataset_file = None

            # Find dataset file
            for ds in datasets:
                if ds["name"] == dataset_name:
                    dataset_file = ds["filename"]
                    break

            if not dataset_file:
                print(f"{Colors.RED}❌ Dataset {dataset_name} not found{Colors.END}")
                continue

            print(f"\n{Colors.CYAN}📈 Benchmark: {bench['name']}{Colors.END}")

            cmd = [
                self.python_cmd,
                "benchmark.py",
                "--data",
                dataset_file,
                "--k",
                str(bench["clusters"]),
                "--repeat",
                str(bench["repeats"]),
                "--out",
                bench["output_file"],
                "--max-iters",
                str(bench["max_iters"]),
                "--procs",
            ] + [str(p) for p in bench["process_counts"]]

            success, output = self.run_command(cmd, f"Benchmark-{bench['name']}")

            all_success &= success

            if success:
                print(f"   ✅ Benchmark saved: {bench['output_file']}")

        return all_success

    def step_5_visualizations(self):
        """Step 5: Generate visualizations"""
        self.total_steps += 1
        self.print_step_header(
            5, "Visualization Generation", "Creating speedup plots and analysis"
        )

        benchmarks = self.config.get("benchmarks", [])
        all_success = True

        for bench in benchmarks:
            if not os.path.exists(bench["output_file"]):
                print(
                    f"{Colors.RED}❌ Benchmark file {bench['output_file']} not found{Colors.END}"
                )
                continue

            print(f"\n{Colors.CYAN}📊 Creating plots for: {bench['name']}{Colors.END}")

            # Basic speedup plot
            plot_file = bench["output_file"].replace(".csv", "_speedup.png")
            success1, output1 = self.run_command(
                [
                    self.python_cmd,
                    "plot_speedup.py",
                    "--csv",
                    bench["output_file"],
                    "--out",
                    plot_file,
                ],
                f"BasicPlot-{bench['name']}",
            )

            # Advanced analysis
            analysis_prefix = bench["output_file"].replace(".csv", "_analysis")
            success2, output2 = self.run_command(
                [
                    self.python_cmd,
                    "analyze_results.py",
                    "--csv",
                    bench["output_file"],
                    "--output",
                    analysis_prefix,
                ],
                f"AdvancedAnalysis-{bench['name']}",
            )

            all_success &= success1 and success2

            if success1 and success2:
                print(f"   ✅ Generated: {plot_file}")
                print(f"   ✅ Generated: {analysis_prefix}_comprehensive.png")
                print(f"   ✅ Generated: {analysis_prefix}_report.txt")

        return all_success

    def step_6_monte_carlo(self):
        """Step 6: Monte Carlo π estimation (bonus)"""
        self.total_steps += 1
        self.print_step_header(
            6, "Monte Carlo π Estimation", "Bonus parallel computation example"
        )

        monte_carlo = self.config.get("monte_carlo", {})

        if not monte_carlo.get("enabled", False):
            print(
                f"{Colors.YELLOW}⏭️  Monte Carlo step skipped (disabled in config){Colors.END}"
            )
            self.success_count += 1  # Count as success since it's optional
            return True

        print(
            f"\n{Colors.CYAN}🎲 Estimating π with {monte_carlo['points']:,} points using {monte_carlo['processes']} processes{Colors.END}"
        )

        success, output = self.run_command(
            [
                self.mpi_cmd,
                "-n",
                str(monte_carlo["processes"]),
                self.python_cmd,
                "mc_pi_mpi.py",
                "--total",
                str(monte_carlo["points"]),
            ],
            "Monte-Carlo-Pi",
        )

        return success

    def generate_final_report(self):
        """Generate comprehensive final report"""
        total_time = time.time() - self.start_time

        print(f"\n{Colors.HEADER}{Colors.BOLD}")
        print("=" * 70)
        print("📊 FINAL EXECUTION REPORT")
        print("=" * 70)
        print(f"{Colors.END}")

        print(
            f"{Colors.CYAN}⏱️  Total Execution Time: {total_time:.1f} seconds ({total_time/60:.1f} minutes){Colors.END}"
        )
        print(
            f"{Colors.GREEN}✅ Successful Steps: {self.success_count}/{self.total_steps}{Colors.END}"
        )

        if self.failed_steps:
            print(f"{Colors.RED}❌ Failed Steps: {len(self.failed_steps)}")
            for step in self.failed_steps:
                print(f"   • {step}")
            print(f"{Colors.END}")

        # Step timing breakdown
        print(f"\n{Colors.YELLOW}⏱️  Step Timing Breakdown:{Colors.END}")
        for step_name, step_time in self.step_times.items():
            print(f"   {step_name:<25}: {step_time:6.1f}s")

        # Generated files summary
        print(f"\n{Colors.BLUE}📁 Generated Files:{Colors.END}")

        file_patterns = [
            "*.npy",
            "*.csv",
            "*_speedup.png",
            "*_comprehensive.png",
            "*_report.txt",
        ]

        import glob

        all_files = []
        for pattern in file_patterns:
            all_files.extend(glob.glob(pattern))

        if all_files:
            for file in sorted(all_files):
                size = os.path.getsize(file)
                if size > 1024 * 1024:
                    size_str = f"{size/(1024*1024):.1f} MB"
                elif size > 1024:
                    size_str = f"{size/1024:.1f} KB"
                else:
                    size_str = f"{size} B"
                print(f"   ✅ {file:<30} ({size_str})")
        else:
            print(f"   {Colors.RED}⚠️  No output files found{Colors.END}")

        # Success assessment
        success_rate = self.success_count / self.total_steps
        if success_rate >= 1.0:
            status_color = Colors.GREEN
            status_msg = "🎉 ALL STEPS COMPLETED SUCCESSFULLY!"
        elif success_rate >= 0.8:
            status_color = Colors.YELLOW
            status_msg = "⚠️  MOSTLY SUCCESSFUL (some optional failures)"
        else:
            status_color = Colors.RED
            status_msg = "❌ MULTIPLE FAILURES - CHECK SETUP"

        print(f"\n{status_color}{Colors.BOLD}")
        print("=" * 70)
        print(f"🎯 STATUS: {status_msg}")
        print("=" * 70)
        print(f"{Colors.END}")

        # Next steps recommendations
        if success_rate >= 0.8:
            print(f"\n{Colors.GREEN}🚀 Next Steps:{Colors.END}")
            print("   1. 📖 Review generated analysis reports (*.txt files)")
            print("   2. 📊 Examine performance plots (*.png files)")
            print("   3. 🔬 Experiment with larger datasets")
            print("   4. 📈 Test with more processes for scaling studies")
            print("   5. ⚙️  Modify config.json for custom experiments")
        else:
            print(f"\n{Colors.RED}🔧 Troubleshooting Steps:{Colors.END}")
            print("   1. 🧪 Run: python test_installation.py")
            print("   2. 📦 Check MPI installation")
            print("   3. 🐍 Verify Python packages: pip install -r requirements.txt")
            print("   4. 📚 Review README.md for detailed setup instructions")

        # Organize files to results directory
        self.organize_results_files()

        return success_rate >= 0.8

    def organize_results_files(self):
        """Organize generated files into results directory"""
        print(f"\n{Colors.CYAN}📂 Organizing files to results directory...{Colors.END}")

        import glob
        import shutil

        # File mappings
        file_mappings = {
            "*.npy": f"{self.results_dir}/datasets",
            "benchmark*.csv": f"{self.results_dir}/benchmarks",
            "demo_benchmark.csv": f"{self.results_dir}/benchmarks",
            "*_speedup.png": f"{self.results_dir}/plots",
            "*_comprehensive.png": f"{self.results_dir}/plots",
            "*_report.txt": f"{self.results_dir}/reports",
        }

        moved_count = 0
        for pattern, dest_dir in file_mappings.items():
            files = glob.glob(pattern)
            for file in files:
                if os.path.isfile(file):
                    dest_path = os.path.join(dest_dir, os.path.basename(file))
                    try:
                        if os.path.exists(dest_path):
                            os.remove(dest_path)  # Remove existing file
                        shutil.move(file, dest_path)
                        moved_count += 1
                        print(f"   📁 Moved: {file} -> {dest_path}")
                    except Exception as e:
                        print(f"   ⚠️  Failed to move {file}: {e}")

        if moved_count > 0:
            print(
                f"{Colors.GREEN}✅ Organized {moved_count} files into {self.results_dir}/ directory{Colors.END}"
            )
            print(
                f"{Colors.BLUE}🔍 Check {self.results_dir}/ for organized results{Colors.END}"
            )
        else:
            print(f"{Colors.YELLOW}ℹ️  No files found to organize{Colors.END}")


def load_config(config_file):
    """Load configuration from JSON file"""
    if os.path.exists(config_file):
        with open(config_file, "r") as f:
            return json.load(f)
    else:
        # Default configuration
        return {
            "datasets": [
                {
                    "name": "small",
                    "filename": "data_small.npy",
                    "size": 50000,
                    "dimensions": 8,
                    "seed": 42,
                },
                {
                    "name": "medium",
                    "filename": "data_medium.npy",
                    "size": 100000,
                    "dimensions": 10,
                    "seed": 42,
                },
            ],
            "single_runs": [
                {
                    "name": "test_small_k3",
                    "dataset": "small",
                    "processes": 4,
                    "clusters": 3,
                    "max_iters": 20,
                },
                {
                    "name": "test_medium_k5",
                    "dataset": "medium",
                    "processes": 4,
                    "clusters": 5,
                    "max_iters": 25,
                },
            ],
            "benchmarks": [
                {
                    "name": "small_scaling",
                    "dataset": "small",
                    "clusters": 3,
                    "process_counts": [1, 2, 4],
                    "repeats": 3,
                    "max_iters": 20,
                    "output_file": "benchmark_small.csv",
                },
                {
                    "name": "medium_scaling",
                    "dataset": "medium",
                    "clusters": 5,
                    "process_counts": [1, 2, 4, 8],
                    "repeats": 3,
                    "max_iters": 25,
                    "output_file": "benchmark_medium.csv",
                },
            ],
            "monte_carlo": {"enabled": True, "points": 50000000, "processes": 6},
        }


def main():
    parser = argparse.ArgumentParser(
        description="Run all steps of Parallel K-Means project automatically",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run_all_steps.py                    # Use default config
  python run_all_steps.py --config my.json  # Use custom config
  python run_all_steps.py --create-config   # Create sample config
        """,
    )

    parser.add_argument(
        "--config", default="run_config.json", help="Configuration file (JSON format)"
    )
    parser.add_argument(
        "--create-config",
        action="store_true",
        help="Create sample configuration file and exit",
    )

    args = parser.parse_args()

    if args.create_config:
        config = load_config("nonexistent.json")  # Get default config
        with open("sample_config.json", "w") as f:
            json.dump(config, f, indent=2)
        print(f"✅ Created sample configuration: sample_config.json")
        print(
            "Edit this file and use: python run_all_steps.py --config sample_config.json"
        )
        return 0

    # Load configuration
    config = load_config(args.config)
    if not os.path.exists(args.config):
        print(f"⚠️  Config file {args.config} not found, using default configuration")

    # Initialize runner
    runner = StepRunner(config)

    # Execute all steps
    try:
        runner.step_1_installation_check()
        runner.step_2_generate_datasets()
        runner.step_3_single_runs()
        runner.step_4_benchmarks()
        runner.step_5_visualizations()
        runner.step_6_monte_carlo()

    except KeyboardInterrupt:
        print(f"\n{Colors.RED}❌ Execution interrupted by user{Colors.END}")
        return 1

    except Exception as e:
        print(f"\n{Colors.RED}❌ Unexpected error: {e}{Colors.END}")
        import traceback

        traceback.print_exc()
        return 1

    # Generate final report
    success = runner.generate_final_report()

    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
