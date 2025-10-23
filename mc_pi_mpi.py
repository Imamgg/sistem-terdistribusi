from mpi4py import MPI
import numpy as np, argparse, time

parser = argparse.ArgumentParser(description="Monte Carlo estimation of pi using MPI")
parser.add_argument(
    "--total", type=int, default=50_000_000, help="Total number of random points"
)
parser.add_argument("--seed", type=int, default=1234, help="Random seed")
args = parser.parse_args()

comm = MPI.COMM_WORLD
rank, size = comm.Get_rank(), comm.Get_size()

# Distribute work among processes
N_per_process = args.total // size
remainder = args.total % size

# Give extra points to first few processes if total doesn't divide evenly
if rank < remainder:
    N = N_per_process + 1
else:
    N = N_per_process

print(f"[Rank {rank}] Processing {N} points out of {args.total} total")

# Use different seed for each process
rng = np.random.default_rng(args.seed + rank)

t0 = time.time()

# Generate random points and count those inside unit circle
x = rng.random(N)
y = rng.random(N)
inside = int(np.count_nonzero(x * x + y * y <= 1.0))

# Reduce results to rank 0
sum_inside = comm.reduce(inside, op=MPI.SUM, root=0)
sum_points = comm.reduce(N, op=MPI.SUM, root=0)

t1 = time.time()

if rank == 0:
    pi_estimate = 4.0 * sum_inside / sum_points
    actual_pi = np.pi
    error = abs(pi_estimate - actual_pi)
    error_percent = (error / actual_pi) * 100

    print(f"\nMonte Carlo Pi Estimation Results:")
    print(f"{'='*40}")
    print(f"Total points processed: {sum_points:,}")
    print(f"Points inside circle: {sum_inside:,}")
    print(f"Estimated pi: {pi_estimate:.8f}")
    print(f"Actual pi: {actual_pi:.8f}")
    print(f"Absolute error: {error:.8f}")
    print(f"Relative error: {error_percent:.6f}%")
    print(f"Execution time: {t1-t0:.4f} seconds")
    print(f"Number of processes: {size}")
    print(f"Points per second: {sum_points/(t1-t0):,.0f}")

    # Theoretical error estimate (standard deviation)
    theoretical_std = np.sqrt(sum_points) / sum_points
    print(f"Theoretical std error: ±{4*theoretical_std:.8f}")

# Show individual process contributions
process_info = comm.gather((rank, N, inside, t1 - t0), root=0)

if rank == 0:
    print(f"Per-process breakdown:")
    print(f"{'Rank':<6}{'Points':<12}{'Inside':<12}{'pi est.':<12}{'Time(s)':<10}")
    print(f"{'-'*60}")
    for r, n, ins, pt_time in process_info:
        local_pi = 4.0 * ins / n if n > 0 else 0
        print(f"{r:<6}{n:<12,}{ins:<12,}{local_pi:<12.6f}{pt_time:<10.4f}")

print(f"[Rank {rank}] Process completed successfully")
