# experiment.py
import cv2
import pandas as pd
from config import IMAGE_SIZES, KERNEL_SIZES, THREAD_COUNTS, REPEATS, OUT_DIR, RNG_SEED
from utils import time_run, make_random_image, ensure_dir

def run_opencv_thread_experiment():
    """
    Runs GaussianBlur with varying cv2.setNumThreads() values.
    Returns a pandas.DataFrame with columns:
      image_size, kernel, threads, seq_mean_s, seq_std_s, par_mean_s, par_std_s, speedup, efficiency
    Also writes CSV to OUT_DIR/opencv_threads_results.csv
    """
    ensure_dir(OUT_DIR)
    results = []

    for size in IMAGE_SIZES:
        img = make_random_image(size, seed=RNG_SEED)
        for k in KERNEL_SIZES:
            # sequential baseline (1 thread)
            cv2.setNumThreads(1)
            _ = cv2.GaussianBlur(img, (k, k), 0)  # warm-up
            seq_mean, seq_std = time_run(cv2.GaussianBlur, img, (k, k), 0, repeats=REPEATS)

            for threads in THREAD_COUNTS:
                cv2.setNumThreads(threads)
                _ = cv2.GaussianBlur(img, (k, k), 0)  # warm-up
                par_mean, par_std = time_run(cv2.GaussianBlur, img, (k, k), 0, repeats=REPEATS)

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
                    "efficiency": float(efficiency)
                })

                print(f"size={size}, kernel={k}, threads={threads}, time={par_mean:.4f}s, speedup={speedup:.3f}, eff={efficiency:.3f}")

    df = pd.DataFrame(results)
    csv_path = f"{OUT_DIR}/opencv_threads_results.csv"
    df.to_csv(csv_path, index=False)
    print(f"Saved CSV -> {csv_path}")
    return df
