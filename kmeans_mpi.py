from mpi4py import MPI
import numpy as np
import argparse, time, os

# ---------------- Args ----------------
parser = argparse.ArgumentParser()
parser.add_argument(
    "--data",
    type=str,
    default=None,
    help="Path to .npy file; jika None akan generate sintetis",
)
parser.add_argument("--n", type=int, default=120_000)
parser.add_argument("--d", type=int, default=10)
parser.add_argument("--k", type=int, default=5)
parser.add_argument("--max-iters", type=int, default=20)
parser.add_argument("--tol", type=float, default=1e-4)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--save-centroids", type=str, default="centroids.npy")
parser.add_argument("--save-labels-sample", type=str, default="labels_sample.npy")
args, _ = parser.parse_known_args()

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

rng = np.random.default_rng(args.seed + rank)

# ------------- Load / Generate Data -------------
if rank == 0:
    t0 = time.time()
    if args.data and os.path.exists(args.data):
        X = np.load(args.data)
        N, D = X.shape
    else:
        # generate jika tidak ada file
        N, D = args.n, args.d
        # Campuran Gaussian agar ada struktur
        means = rng.normal(0, 5, size=(args.k, D))
        X = np.vstack(
            [
                rng.multivariate_normal(means[i], np.eye(D), size=N // args.k)
                for i in range(args.k)
            ]
            + [
                rng.multivariate_normal(
                    means[0], np.eye(D), size=N - (N // args.k) * args.k
                )
            ]
        )
        X = X.astype(np.float32)
    # split ke list untuk scatter (pickle-based; cukup untuk tugas kuliah)
    splits = np.array_split(X, size, axis=0)
    # init centroid acak dari data
    init_idx = np.random.default_rng(args.seed).choice(
        X.shape[0], args.k, replace=False
    )
    centroids = X[init_idx].astype(np.float32)
    t_load = time.time() - t0
    print(f"[Rank 0] Data loaded/generated: shape={X.shape}, load_time={t_load:.2f}s")
else:
    splits = None
    centroids = None
    t_load = None

# Broadcast dimensi & centroid awal (kompatibilitas)
centroids = comm.bcast(centroids, root=0)
Xi = comm.scatter(splits, root=0)  # shard lokal (ni, D)

if rank == 0:
    print(
        f"[Rank 0] Starting K-Means with K={args.k}, max_iters={args.max_iters}, tol={args.tol}"
    )
    print(f"[Rank 0] Using {size} processes, local shard size: {Xi.shape}")
else:
    print(f"[Rank {rank}] Received local shard size: {Xi.shape}")

# ------------- Iterasi K-Means -------------
total_start = time.time()
it = 0
while it < args.max_iters:
    it += 1
    iter_start = time.time()

    # compute distance ke tiap centroid
    # Xi: (ni, D), centroids: (K, D)
    # (Xi - c)^2 → (ni, K)
    dists = ((Xi[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
    labels = dists.argmin(axis=1)

    K, D = centroids.shape[0], centroids.shape[1]
    local_sum = np.zeros((K, D), dtype=np.float64)
    local_cnt = np.zeros(K, dtype=np.int64)

    for k in range(K):
        mask = labels == k
        if mask.any():
            local_sum[k] = Xi[mask].sum(axis=0)
            local_cnt[k] = int(mask.sum())

    # Allreduce untuk agregasi global
    global_sum = np.zeros_like(local_sum)
    global_cnt = np.zeros_like(local_cnt)
    comm.Allreduce(local_sum, global_sum, op=MPI.SUM)
    comm.Allreduce(local_cnt, global_cnt, op=MPI.SUM)

    new_centroids = centroids.astype(np.float64)
    nz = global_cnt > 0
    new_centroids[nz] = global_sum[nz] / global_cnt[nz][:, None]
    shift = np.linalg.norm(new_centroids - centroids)
    centroids = new_centroids.astype(np.float32)

    iter_time = time.time() - iter_start
    if rank == 0:
        print(
            f"[iter {it}] shift={shift:.6f}, time={iter_time:.3f}s, cluster_counts={global_cnt}"
        )

    if shift < args.tol:
        if rank == 0:
            print(f"[Rank 0] Convergence achieved at iteration {it}")
        break

total_time = time.time() - total_start

# ------------- Output -------------
# Kumpulkan sebagian label untuk laporan
labels_part = labels.astype(np.int32)
labels_all = comm.gather(labels_part, root=0)

if rank == 0:
    labels_cat = np.concatenate(labels_all)
    np.save(args.save_centroids, centroids)
    np.save(args.save_labels_sample, labels_cat[: min(5000, labels_cat.size)])
    print(f"[Rank 0] Total execution time: {total_time:.2f}s")
    print(f"[Rank 0] Centroids saved to: {args.save_centroids}")
    print(f"[Rank 0] Sample labels saved to: {args.save_labels_sample}")
    print(f"[Rank 0] Final centroids shape: {centroids.shape}")
    print(f"[Rank 0] Converged after {it} iterations")

# Sinkronisasi akhir
comm.Barrier()
if rank == 0:
    print("[Rank 0] All processes completed successfully!")
