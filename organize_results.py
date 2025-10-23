#!/usr/bin/env python3
"""
Script untuk mengorganisir hasil eksperimen ke dalam folder results
Memindahkan file-file output ke struktur folder yang rapi
"""

import os
import shutil
import glob
from pathlib import Path
import configparser


def read_config():
    """Baca konfigurasi dari config.ini"""
    config = configparser.ConfigParser()
    config.read("config.ini")

    results_dir = config.get("Files", "results_dir", fallback="results/")
    return results_dir.rstrip("/")


def create_results_structure(results_dir):
    """Buat struktur folder untuk hasil"""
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
        print(f"✅ Created folder: {folder}")


def move_files_to_results(results_dir):
    """Pindahkan file-file hasil ke folder yang sesuai"""

    # Pola file dan tujuan folder
    file_mappings = {
        # Dataset files
        "*.npy": f"{results_dir}/datasets",
        # Benchmark CSV files
        "benchmark*.csv": f"{results_dir}/benchmarks",
        "demo_benchmark.csv": f"{results_dir}/benchmarks",
        # Plot files
        "*_speedup.png": f"{results_dir}/plots",
        "*_comprehensive.png": f"{results_dir}/plots",
        "*_analysis.png": f"{results_dir}/plots",
        "speedup*.png": f"{results_dir}/plots",
        # Report files
        "*_report.txt": f"{results_dir}/reports",
        "*_analysis_*.txt": f"{results_dir}/reports",
        "analysis_report.txt": f"{results_dir}/reports",
    }

    moved_files = []

    for pattern, dest_dir in file_mappings.items():
        files = glob.glob(pattern)

        for file in files:
            if os.path.isfile(file):
                dest_path = os.path.join(dest_dir, os.path.basename(file))

                # Jika file sudah ada, buat backup
                if os.path.exists(dest_path):
                    backup_path = f"{dest_path}.backup"
                    if os.path.exists(backup_path):
                        os.remove(backup_path)
                    os.rename(dest_path, backup_path)
                    print(f"📦 Backup existing: {dest_path} -> {backup_path}")

                shutil.move(file, dest_path)
                moved_files.append((file, dest_path))
                print(f"📁 Moved: {file} -> {dest_path}")

    return moved_files


def create_index_file(results_dir, moved_files):
    """Buat file index untuk memudahkan navigasi hasil"""
    index_file = f"{results_dir}/README.md"

    with open(index_file, "w", encoding="utf-8") as f:
        f.write("# Hasil Eksperimen K-Means Paralel\n\n")
        f.write("Folder ini berisi hasil eksperimen yang telah diorganisir.\n\n")

        f.write("## Struktur Folder\n\n")
        f.write("- `datasets/` - File dataset (.npy) yang digunakan untuk eksperimen\n")
        f.write("- `benchmarks/` - Hasil benchmark dalam format CSV\n")
        f.write("- `plots/` - Visualisasi hasil (grafik speedup, analysis)\n")
        f.write("- `reports/` - Laporan text hasil analysis\n")
        f.write("- `centroids/` - File centroids hasil clustering\n\n")

        f.write("## File yang Dipindahkan\n\n")
        if moved_files:
            for old_path, new_path in moved_files:
                f.write(f"- `{old_path}` → `{new_path}`\n")
        else:
            f.write("Tidak ada file yang dipindahkan.\n")

        f.write(f"\n## Tips\n\n")
        f.write("- Lihat file CSV di folder `benchmarks/` untuk data mentah\n")
        f.write("- Buka file PNG di folder `plots/` untuk visualisasi\n")
        f.write("- Baca file TXT di folder `reports/` untuk analysis detail\n")

    print(f"[INDEX] Created index: {index_file}")


def list_current_files():
    """List file-file yang akan dipindahkan"""
    patterns = ["*.npy", "*.csv", "*.png", "*_report.txt", "*_analysis*.txt"]

    files_found = []
    for pattern in patterns:
        files_found.extend(glob.glob(pattern))

    # Remove duplicates and filter out directories
    files_found = list(set([f for f in files_found if os.path.isfile(f)]))

    return sorted(files_found)


def main():
    print("🗂️  Organize Results - Pengorganisir Hasil Eksperimen")
    print("=" * 60)

    # Baca konfigurasi
    try:
        results_dir = read_config()
        print(f"📋 Results directory from config: {results_dir}")
    except Exception as e:
        results_dir = "results"
        print(f"⚠️  Could not read config, using default: {results_dir}")
        print(f"    Error: {e}")

    # List file yang akan dipindahkan
    current_files = list_current_files()

    if not current_files:
        print("ℹ️  No result files found to organize.")
        print("   Make sure you have run experiments first.")
        return

    print(f"\n📁 Found {len(current_files)} files to organize:")
    for file in current_files:
        size = os.path.getsize(file)
        if size > 1024 * 1024:
            size_str = f"{size/(1024*1024):.1f} MB"
        elif size > 1024:
            size_str = f"{size/1024:.1f} KB"
        else:
            size_str = f"{size} B"
        print(f"   [FILE] {file} ({size_str})")

    # Konfirmasi user
    print(f"\n[?] Organize files into '{results_dir}/' folder? (y/N): ", end="")

    try:
        choice = input().strip().lower()
        if choice not in ["y", "yes"]:
            print("❌ Operation cancelled.")
            return
    except KeyboardInterrupt:
        print("\n❌ Operation cancelled.")
        return

    print(f"\n🚀 Starting organization...")

    # Buat struktur folder
    create_results_structure(results_dir)

    # Pindahkan file
    moved_files = move_files_to_results(results_dir)

    # Buat file index
    create_index_file(results_dir, moved_files)

    print(f"\n[SUCCESS] Organization completed!")
    print(f"[MOVED] {len(moved_files)} files moved to '{results_dir}/' folder")
    print(f"[INFO] Check '{results_dir}/README.md' for details")


if __name__ == "__main__":
    main()
