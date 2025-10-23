import argparse, numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--out", type=str, default="data.npy")
parser.add_argument("--n", type=int, default=120_000)
parser.add_argument("--d", type=int, default=10)
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()

rng = np.random.default_rng(args.seed)
# Data sintetis: campuran 3 Gaussian agar ada struktur cluster
means = rng.normal(0, 5, size=(3, args.d))
cov = np.eye(args.d)
parts = [args.n // 3, args.n // 3, args.n - 2 * (args.n // 3)]
X = np.vstack(
    [rng.multivariate_normal(means[i], cov, size=parts[i]) for i in range(3)]
).astype(np.float32)
np.save(args.out, X)
print(f"Saved dataset to {args.out} with shape {X.shape}")
