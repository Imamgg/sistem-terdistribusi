# Parallel K-Means Clustering dengan MPI (Python)

**Studi Kasus**: Implementasi algoritme K-Means paralel menggunakan MPI untuk clustering dataset besar dengan evaluasi performa speedup dan efficiency.

## 🎯 Tujuan Proyek

Mengimplementasikan algoritme K-Means clustering secara paralel menggunakan MPI (Message Passing Interface) untuk:

- Mengurangi waktu komputasi pada dataset besar (≥100k sampel)
- Menganalisis speedup dan efficiency dengan variasi jumlah proses
- Mempelajari komunikasi paralel: `Scatter`, `Bcast`, `Allreduce`, `Gather`

## 📁 Struktur Proyek

```
mpi-kmeans/
├── README.md                 # Dokumentasi lengkap
├── requirements.txt          # Dependensi Python
├── main.py                   # Entry point utama
├── kmeans_mpi.py            # Implementasi K-Means paralel
├── dataset_gen.py           # Generator dataset sintetis
├── benchmark.py             # Pengujian performa multi-proses
├── plot_speedup.py          # Visualisasi speedup & efficiency
└── mc_pi_mpi.py            # Bonus: Monte Carlo π estimation
```

## 🔧 Instalasi & Setup

### Prerequisites

- Python 3.8+
- MPI implementation (OpenMPI, MPICH, atau MS-MPI untuk Windows)
- Git (opsional)

### Windows (MS-MPI)

```powershell
# Install MS-MPI dari Microsoft
# Download: https://www.microsoft.com/en-us/download/details.aspx?id=57467

# Setup virtual environment
python -m venv .venv
.venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt
```

### Linux/Mac (OpenMPI)

```bash
# Install OpenMPI (Ubuntu/Debian)
sudo apt-get install openmpi-bin openmpi-common libopenmpi-dev

# Setup virtual environment
python -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

## 🚀 Quick Start

### Option 1: Automatic Demo (Recommended)

```bash
# Windows
setup_windows.bat
python run_demo.py

# Linux/Mac
chmod +x setup_linux.sh
./setup_linux.sh
python run_demo.py
```

### Option 2: Step-by-Step

#### 1. Test Installation

```bash
python test_installation.py
```

#### 2. Generate Dataset

```bash
# Dataset 200k samples x 12 dimensi
python dataset_gen.py --out data.npy --n 200000 --d 12 --seed 42
```

#### 3. Single K-Means Run

```bash
# Windows (MS-MPI)
mpiexec -n 4 python kmeans_mpi.py --data data.npy --k 6 --max-iters 30

# Linux/Mac (OpenMPI)
mpirun -np 4 python kmeans_mpi.py --data data.npy --k 6 --max-iters 30
```

#### 4. Performance Benchmark

```bash
# Test dengan 1, 2, 4, 8 proses (3 percobaan per konfigurasi)
python benchmark.py --data data.npy --k 6 --procs 1 2 4 8 --repeat 3 --out bench.csv
```

#### 5. Advanced Analysis

```bash
python plot_speedup.py --csv bench.csv --out speedup.png --show
python analyze_results.py --csv bench.csv --output analysis --show
```

#### 6. Bonus: Monte Carlo π

```bash
mpiexec -n 8 python mc_pi_mpi.py --total 100000000
```

### Option 3: Using Main Entry Point

```bash
python main.py demo                    # Complete demo
python main.py dataset --n 100000     # Generate dataset
python main.py kmeans --k 5 --procs 4 # Run K-Means
python main.py benchmark --procs 1 2 4 8  # Benchmark
```

## 📊 Parameter Konfigurasi

### kmeans_mpi.py

- `--data`: Path dataset (.npy file)
- `--k`: Jumlah cluster (default: 5)
- `--max-iters`: Maksimum iterasi (default: 20)
- `--tol`: Toleransi konvergensi (default: 1e-4)
- `--seed`: Random seed (default: 42)

### benchmark.py

- `--procs`: List jumlah proses untuk diuji (default: [1,2,4,8])
- `--repeat`: Jumlah percobaan per konfigurasi (default: 3)
- `--out`: File output hasil benchmark (.csv)

## 🏗️ Arsitektur Algoritme

### Desain Paralel K-Means

```
1. Master (Rank 0):
   - Load/generate dataset
   - Split data → array_split()
   - Initialize centroids (random sampling)

2. Scatter Phase:
   - Distribute data shards ke semua proses
   - Broadcast centroids ke semua proses

3. Iterative Phase (Loop):
   a. Local Assignment:
      - Hitung jarak Euclidean: ||xi - ck||²
      - Assign label cluster terdekat

   b. Local Aggregation:
      - Sum koordinat per cluster
      - Count anggota per cluster

   c. Global Reduction:
      - MPI.Allreduce(local_sum, global_sum)
      - MPI.Allreduce(local_count, global_count)

   d. Centroid Update:
      - new_centroid[k] = global_sum[k] / global_count[k]
      - Check convergence: ||new - old|| < tolerance

4. Output Phase:
   - Gather labels dari semua proses
   - Save final centroids & sample labels
```

### Komunikasi MPI

| Primitif    | Fungsi                 | Kompleksitas |
| ----------- | ---------------------- | ------------ |
| `Scatter`   | Distribusi data chunks | O(N/P)       |
| `Bcast`     | Broadcast centroids    | O(log P)     |
| `Allreduce` | Agregasi sum & count   | O(log P)     |
| `Gather`    | Kumpul hasil labels    | O(N/P)       |

## 📈 Metrik Evaluasi

### Speedup

```
S(p) = T₁ / Tₚ
```

- T₁: waktu eksekusi 1 proses
- Tₚ: waktu eksekusi p proses

### Efficiency

```
E(p) = S(p) / p = T₁ / (p × Tₚ)
```

### Scalability

- **Strong scaling**: dataset tetap, tambah proses
- **Weak scaling**: dataset/proses tetap, tambah keduanya

## 🧪 Contoh Hasil Eksperimen

```
Dataset: 200,000 × 12, K=6, max_iters=30

procs | mean_time(s) | speedup | efficiency
------|-------------|---------|----------
  1   |    45.23    |  1.00   |   1.00
  2   |    24.12    |  1.87   |   0.94
  4   |    12.95    |  3.49   |   0.87
  8   |     7.56    |  5.98   |   0.75
 16   |     4.23    | 10.69   |   0.67
```

## ⚡ Optimisasi & Limitasi

### Kelebihan

- ✅ Load balancing otomatis via `array_split`
- ✅ Komunikasi efisien dengan `Allreduce`
- ✅ Konvergensi detection paralel
- ✅ Memory distributed (scalable untuk big data)

### Limitasi & Improvement

- ⚠️ Scatter menggunakan pickle (overhead untuk dataset sangat besar)
- ⚠️ Blocking communication (bisa dioptimasi dengan non-blocking)
- ⚠️ Centroid initialization hanya di rank 0

### Future Work

- `Scatterv`/`Gatherv` untuk distribusi data yang lebih efisien
- Non-blocking communication (`Isend`/`Irecv`) untuk overlap
- K-Means++ initialization paralel
- Checkpointing untuk fault tolerance

## 🐛 Troubleshooting

### MPI Installation Issues

```bash
# Check MPI installation
mpiexec --version

# Test MPI basic functionality
mpiexec -n 2 python -c "from mpi4py import MPI; print(f'Rank {MPI.COMM_WORLD.Get_rank()}')"
```

### Common Errors

1. **"mpi4py not found"**: Install via `pip install mpi4py`
2. **"mpiexec not recognized"**: Add MPI bin directory to PATH
3. **Hang pada Allreduce**: Pastikan semua proses mencapai komunikasi point yang sama
4. **Memory issues**: Kurangi ukuran dataset atau tambah proses

## 📚 Referensi

1. **MPI Tutorial**: https://mpi4py.readthedocs.io/
2. **K-Means Algorithm**: Lloyd, S. (1982). "Least squares quantization in PCM"
3. **Parallel Computing**: Foster, I. (1995). "Designing and Building Parallel Programs"
4. **Benchmarking**: Dongarra, J. et al. "Performance of various computers using standard linear equations software"

## 👥 Kontribusi

Proyek ini dikembangkan untuk mata kuliah **Sistem Terdistribusi**.

**Author**: [Imam Syafii]
**Institusi**: [Universitas Trunojoyo Madura]  
**Semester**: 2025-2026

## 📄 Lisensi

MIT License - bebas digunakan untuk keperluan akademik dan penelitian.

---

**Happy Parallel Computing! 🚀**
