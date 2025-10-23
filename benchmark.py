import argparse, subprocess, time, csv, sys

parser = argparse.ArgumentParser()
parser.add_argument("--data", type=str, default="data.npy")
parser.add_argument("--k", type=int, default=6)
parser.add_argument("--procs", type=int, nargs="+", default=[1, 2, 4, 8])
parser.add_argument("--repeat", type=int, default=3)
parser.add_argument("--out", type=str, default="bench.csv")
parser.add_argument("--max-iters", type=int, default=30)
args = parser.parse_args()

print(f"Starting benchmark with processes: {args.procs}")
print(f"Dataset: {args.data}, K={args.k}, Repeats={args.repeat}")
print("-" * 50)

rows = [("procs", "trial", "seconds")]
for p in args.procs:
    print(f"\nTesting with {p} processes...")
    for r in range(args.repeat):
        t0 = time.time()
        cmd = [
            "mpiexec",
            "-n",
            str(p),
            "python",
            "kmeans_mpi.py",
            "--data",
            args.data,
            "--k",
            str(args.k),
            "--max-iters",
            str(args.max_iters),
        ]
        print(f'  Trial {r+1}/{args.repeat}: {" ".join(cmd)}')

        try:
            result = subprocess.run(
                cmd, capture_output=True, text=True, timeout=300
            )  # 5 min timeout
            rc = result.returncode
            if rc != 0:
                print(f"    ERROR: Process failed with return code {rc}")
                print(f"    STDERR: {result.stderr}")
                continue
        except subprocess.TimeoutExpired:
            print(f"    ERROR: Process timed out after 300 seconds")
            continue
        except Exception as e:
            print(f"    ERROR: Exception occurred: {e}")
            continue

        dt = time.time() - t0
        print(f"    Completed in {dt:.2f} seconds")
        rows.append((p, r + 1, dt))

with open(args.out, "w", newline="") as f:
    w = csv.writer(f)
    w.writerows(rows)

print(f"\nBenchmark completed! Results saved to {args.out}")
print(f"Total data points collected: {len(rows)-1}")

# Print summary
if len(rows) > 1:
    print("\nSummary:")
    import pandas as pd

    try:
        df = pd.DataFrame(rows[1:], columns=rows[0])
        df["seconds"] = pd.to_numeric(df["seconds"])
        summary = (
            df.groupby("procs")["seconds"].agg(["mean", "std", "min", "max"]).round(2)
        )
        print(summary)
    except:
        print("Summary unavailable (pandas not available or no valid data)")
