# utils.py
import numpy as np
import time
import os

def time_run(func, *args, repeats=1):
    """Return (mean, std) timing (seconds) across repeats for func(*args)."""
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        func(*args)
        t1 = time.perf_counter()
        times.append(t1 - t0)
    arr = np.array(times, dtype=float)
    return float(arr.mean()), float(arr.std(ddof=0))

def make_random_image(size, seed=None):
    """Return a random uint8 RGB image of shape (size,size,3)."""
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size=(size, size, 3), dtype=np.uint8)

def ensure_dir(path):
    os.makedirs(path, exist_ok=True)
