import cv2
import pandas as pd
import psutil
import numpy as np
import tracemalloc
from config import IMAGE_SIZES, KERNEL_SIZES, THREAD_COUNTS, REPEATS, OUT_DIR, RNG_SEED
from utils import time_run, make_random_image, ensure_dir

def measure_peak_memory(func, *args, **kwargs):
    """
    Runs a function and returns its runtime and peak memory (in MB).
    Uses tracemalloc to measure actual allocations.
    """
    tracemalloc.start()
    start_time = psutil.Process().cpu_times().user
    result = func(*args, **kwargs)
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    end_time = psutil.Process().cpu_times().user
    runtime = end_time - start_time
    return result, runtime, peak / (1024 * 1024)  # MB

def run_opencv_thread_experiment():
    """
    Runs GaussianBlur with varying cv2.setNumThreads() values.
    Tracks true peak memory (MB) using tracemalloc.
    Returns a pandas.DataFrame and saves a CSV.
    """
    ensure_dir(OUT_DIR)
    results = []

    for size in IMAGE_SIZES:
        img = make_random_image(size, seed=RNG_SEED)
        for k in KERNEL_SIZES:
            # Sequential baseline (1 thread)
            cv2.setNumThreads(1)
            _ = cv2.GaussianBlur(img, (k, k), 0)
            seq_mean, seq_std = time_run(cv2.GaussianBlur, img, (k, k), 0, repeats=REPEATS)

            for threads in THREAD_COUNTS:
                cv2.setNumThreads(threads)
                _ = cv2.GaussianBlur(img, (k, k), 0)  # warm-up

                # Measure with tracemalloc
                times, peaks = [], []
                for _ in range(REPEATS):
                    tracemalloc.start()
                    start_time = psutil.Process().cpu_times().user
                    _ = cv2.GaussianBlur(img, (k, k), 0)
                    current, peak = tracemalloc.get_traced_memory()
                    tracemalloc.stop()
                    end_time = psutil.Process().cpu_times().user
                    times.append(end_time - start_time)
                    peaks.append(peak / (1024 * 1024))  # MB

                par_mean = np.mean(times)
                par_std = np.std(times)
                peak_memory = np.mean(peaks)

                # Compute performance metrics
                speedup = seq_mean / par_mean if par_mean > 0 else 0.0
                efficiency = speedup / threads if threads > 0 else 0.0

                results.append({
                    "image_size": f"{size}x{size}",
                    "kernel": int(k),
                    "threads": int(threads),
                    "seq_mean_s": float(seq_mean),
                    "seq_std_s": float(seq_std),
                    "par_mean_s": float(par_mean),
                    "par_std_s": float(par_std),
                    "speedup": float(speedup),
                    "efficiency": float(efficiency),
                    "peak_memory_MB": float(peak_memory)
                })

                print(
                    f"size={size}, kernel={k}, threads={threads}, "
                    f"time={par_mean:.4f}s, speedup={speedup:.3f}, eff={efficiency:.3f}, "
                    f"mem={peak_memory:.2f}MB"
                )

    df = pd.DataFrame(results)
    csv_path = f"{OUT_DIR}/opencv_threads_results_with_memory.csv"
    df.to_csv(csv_path, index=False)
    print(f"\n✅ Saved CSV -> {csv_path}")
    return df
