#!/usr/bin/env python3
"""
Test script untuk memverifikasi instalasi MPI dan komponen lainnya
"""

import sys
import subprocess
import os


def test_python_packages():
    """Test required Python packages"""
    print("🔍 Testing Python packages...")

    packages = {
        "numpy": 'import numpy; print(f"numpy {numpy.__version__}")',
        "pandas": 'import pandas; print(f"pandas {pandas.__version__}")',
        "matplotlib": 'import matplotlib; print(f"matplotlib {matplotlib.__version__}")',
        "mpi4py": 'from mpi4py import MPI; print(f"mpi4py {MPI.Get_version()}")',
    }

    results = {}
    for name, test_cmd in packages.items():
        try:
            result = subprocess.run(
                [sys.executable, "-c", test_cmd],
                capture_output=True,
                text=True,
                timeout=10,
            )
            if result.returncode == 0:
                print(f"  ✅ {result.stdout.strip()}")
                results[name] = True
            else:
                print(f"  ❌ {name}: {result.stderr.strip()}")
                results[name] = False
        except Exception as e:
            print(f"  ❌ {name}: {str(e)}")
            results[name] = False

    return all(results.values())


def test_mpi_executable():
    """Test MPI executable"""
    print("\n🔍 Testing MPI executable...")

    mpi_commands = ["mpiexec", "mpirun"]

    for cmd in mpi_commands:
        try:
            result = subprocess.run([cmd], capture_output=True, text=True, timeout=5)
            if result.returncode == 0:
                version_line = result.stdout.split("\n")[0]
                print(f"  ✅ {cmd}: {version_line}")
                return cmd
        except FileNotFoundError:
            print(f"  ❌ {cmd}: not found")
        except Exception as e:
            print(f"  ❌ {cmd}: {str(e)}")

    print("  ❌ No MPI executable found!")
    return None


def test_mpi_python_integration(mpi_cmd):
    """Test MPI + Python integration"""
    print("\n🔍 Testing MPI + Python integration...")

    test_script = """
from mpi4py import MPI
import sys

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

print(f"Process {rank}/{size} on {MPI.Get_processor_name()}", flush=True)

if rank == 0:
    data = list(range(10))
    print(f"Root broadcasting data: {data}", flush=True)
else:
    data = None

data = comm.bcast(data, root=0)
local_sum = sum(data[rank::size])

all_sums = comm.gather(local_sum, root=0)

if rank == 0:
    total = sum(all_sums)
    expected = sum(range(10))
    print(f"Distributed sum: {total}, Expected: {expected}", flush=True)
    print("SUCCESS: MPI communication working!" if total == expected else "FAILED: Communication error")
"""

    try:
        with open("mpi_test_temp.py", "w") as f:
            f.write(test_script)

        result = subprocess.run(
            [mpi_cmd, "-n", "3", sys.executable, "mpi_test_temp.py"],
            capture_output=True,
            text=True,
            timeout=30,
        )

        os.remove("mpi_test_temp.py")

        if result.returncode == 0 and "SUCCESS" in result.stdout:
            print("  ✅ MPI + Python integration working!")
            print("  📋 Test output:")
            for line in result.stdout.strip().split("\n"):
                print(f"     {line}")
            return True
        else:
            print("  ❌ MPI + Python integration failed!")
            print("  📋 stdout:", result.stdout)
            print("  📋 stderr:", result.stderr)
            return False

    except Exception as e:
        print(f"  ❌ Error during MPI test: {e}")
        return False


def test_dataset_generation():
    """Test dataset generation"""
    print("\n🔍 Testing dataset generation...")

    try:
        result = subprocess.run(
            [
                sys.executable,
                "dataset_gen.py",
                "--out",
                "test_data.npy",
                "--n",
                "1000",
                "--d",
                "5",
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )

        if result.returncode == 0 and os.path.exists("test_data.npy"):
            print("  ✅ Dataset generation working!")
            print(f"  📋 {result.stdout.strip()}")

            # Check dataset
            import numpy as np

            data = np.load("test_data.npy")
            print(f"  📊 Generated dataset shape: {data.shape}, dtype: {data.dtype}")

            os.remove("test_data.npy")
            return True
        else:
            print("  ❌ Dataset generation failed!")
            print("  📋 stderr:", result.stderr)
            return False

    except Exception as e:
        print(f"  ❌ Error during dataset test: {e}")
        return False


def main():
    print("[TEST] MPI K-Means Project - Installation Test")
    print("=" * 50)

    # Test 1: Python packages
    packages_ok = test_python_packages()

    # Test 2: MPI executable
    mpi_cmd = test_mpi_executable()

    # Test 3: MPI + Python integration (only if MPI found)
    integration_ok = False
    if mpi_cmd and packages_ok:
        integration_ok = test_mpi_python_integration(mpi_cmd)

    # Test 4: Dataset generation (only if packages OK)
    dataset_ok = False
    if packages_ok:
        dataset_ok = test_dataset_generation()

    # Summary
    print("\n" + "=" * 50)
    print("📊 TEST SUMMARY:")
    print(f"  Python packages: {'✅ PASS' if packages_ok else '❌ FAIL'}")
    print(f"  MPI executable: {'✅ PASS' if mpi_cmd else '❌ FAIL'}")
    print(f"  MPI integration: {'✅ PASS' if integration_ok else '❌ FAIL'}")
    print(f"  Dataset generation: {'✅ PASS' if dataset_ok else '❌ FAIL'}")

    all_ok = packages_ok and mpi_cmd and integration_ok and dataset_ok

    print(
        f"\n🎯 OVERALL STATUS: {'✅ ALL TESTS PASSED' if all_ok else '❌ SOME TESTS FAILED'}"
    )

    if all_ok:
        print("\n🚀 Ready to run the project!")
        print("Next steps:")
        print("  python main.py demo")
        print("  python main.py dataset --n 50000")
        print("  python main.py kmeans --k 3 --procs 2")
    else:
        print("\n🔧 Fix the failed components before proceeding.")
        print("Refer to README.md for installation instructions.")

    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
