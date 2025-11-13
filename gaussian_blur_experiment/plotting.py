# plotting.py
import matplotlib.pyplot as plt
import os
import pandas as pd
from config import OUT_DIR, IMAGE_SIZES, KERNEL_SIZES

def plot_all(df: pd.DataFrame):
    """Generate and save Time, Speedup, Efficiency plots for each (size,kernel)."""
    ensure_out_dir(OUT_DIR)
    for size in IMAGE_SIZES:
        for k in KERNEL_SIZES:
            sub = df[(df["image_size"] == f"{size}x{size}") & (df["kernel"] == k)]
            if sub.empty:
                continue

            # Time vs Threads (parallel times) with sequential baseline line
            plt.figure()
            plt.plot(sub["threads"], sub["par_mean_s"], marker='o', label="Parallel time")
            plt.axhline(y=sub["seq_mean_s"].iloc[0], color='r', linestyle='--', label="Sequential (1 thread)")
            plt.xlabel("Threads")
            plt.ylabel("Execution time (s)")
            plt.title(f"Time vs Threads — size={size}, kernel={k}")
            plt.legend()
            plt.grid(True)
            plt.savefig(os.path.join(OUT_DIR, f"time_vs_threads_{size}_k{k}.png"))
            plt.close()

            # Speedup vs Threads
            plt.figure()
            plt.plot(sub["threads"], sub["speedup"], marker='o')
            plt.xlabel("Threads")
            plt.ylabel("Speedup (T1 / Tn)")
            plt.title(f"Speedup vs Threads — size={size}, kernel={k}")
            plt.grid(True)
            plt.savefig(os.path.join(OUT_DIR, f"speedup_vs_threads_{size}_k{k}.png"))
            plt.close()

            # Efficiency vs Threads
            plt.figure()
            plt.plot(sub["threads"], sub["efficiency"], marker='o')
            plt.xlabel("Threads")
            plt.ylabel("Efficiency")
            plt.title(f"Efficiency vs Threads — size={size}, kernel={k}")
            plt.grid(True)
            plt.savefig(os.path.join(OUT_DIR, f"efficiency_vs_threads_{size}_k{k}.png"))
            plt.close()

    print("Saved plots in:", OUT_DIR)

def ensure_out_dir(path):
    os.makedirs(path, exist_ok=True)
