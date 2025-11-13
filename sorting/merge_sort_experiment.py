import multiprocessing
import random
import time
import csv
import matplotlib.pyplot as plt
import os
from datetime import datetime

# ==============================
# Merge Sort Functions
# ==============================
def merge(left, right):
    result = []
    i = j = 0
    while i < len(left) and j < len(right):
        if left[i] <= right[j]:
            result.append(left[i])
            i += 1
        else:
            result.append(right[j])
            j += 1
    result.extend(left[i:])
    result.extend(right[j:])
    return result


def merge_sort(arr):
    if len(arr) <= 1:
        return arr
    mid = len(arr) // 2
    left = merge_sort(arr[:mid])
    right = merge_sort(arr[mid:])
    return merge(left, right)


def parallel_merge_sort(arr, threshold=50_000):
    num_processes = multiprocessing.cpu_count()

    if len(arr) <= threshold or num_processes == 1:
        return merge_sort(arr)

    chunk_size = len(arr) // num_processes
    chunks = [arr[i * chunk_size:(i + 1) * chunk_size] for i in range(num_processes)]
    if len(arr) % num_processes:
        chunks[-1].extend(arr[num_processes * chunk_size:])

    with multiprocessing.Pool(processes=num_processes) as pool:
        sorted_chunks = pool.map(merge_sort, chunks)

    while len(sorted_chunks) > 1:
        extra = sorted_chunks.pop() if len(sorted_chunks) % 2 == 1 else None
        sorted_chunks = [merge(sorted_chunks[i], sorted_chunks[i + 1])
                         for i in range(0, len(sorted_chunks), 2)]
        if extra:
            sorted_chunks.append(extra)

    return sorted_chunks[0]


# ==============================
# Experiment Section
# ==============================
if __name__ == "__main__":
    # Experiment Parameters
    threshold = 500_000     # Change this to test: 10_000, 50_000, 100_000, etc.
    sizes = [1_000, 10_000, 50_000, 100_000, 250_000, 500_000, 1_000_000, 2_000_000]
    num_cores = multiprocessing.cpu_count()

    # Create unique folder for results
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    folder_name = f"results_{timestamp}_threshold_{threshold}"
    os.makedirs(folder_name, exist_ok=True)

    results = []

    print(f"\nRunning on {num_cores} CPU cores with threshold = {threshold}")
    print(f"Results will be saved in folder: {folder_name}\n")

    for size in sizes:
        arr = [random.randint(0, 1_000_000) for _ in range(size)]

        # Sequential
        t1 = time.time()
        seq_sorted = merge_sort(arr)
        t2 = time.time()
        seq_time = t2 - t1

        # Parallel
        t1 = time.time()
        par_sorted = parallel_merge_sort(arr, threshold=threshold)
        t2 = time.time()
        par_time = t2 - t1

        assert seq_sorted == par_sorted

        # Prevent division by zero
        if par_time == 0:
            print(f"⚠️  Parallel sort completed too quickly for size {size}, skipping this sample.")
            continue

        speedup = seq_time / par_time
        efficiency = speedup / num_cores

        results.append([size, seq_time, par_time, speedup, efficiency])

        print(f"Size: {size:,}")
        print(f"Sequential: {seq_time:.4f}s | Parallel: {par_time:.4f}s | "
          f"Speedup: {speedup:.2f}x | Efficiency: {efficiency:.2f}")
        print("-" * 60)


    # Save results to CSV
    csv_path = os.path.join(folder_name, "results.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Input Size", "Sequential Time", "Parallel Time", "Speedup", "Efficiency"])
        writer.writerows(results)

    # Save experiment info
    info_path = os.path.join(folder_name, "info.txt")
    with open(info_path, "w") as f:
        f.write(f"Experiment Date: {timestamp}\n")
        f.write(f"Threshold: {threshold}\n")
        f.write(f"CPU Cores: {num_cores}\n")
        f.write(f"Input Sizes: {sizes}\n")

    # Prepare data for graphs
    sizes = [r[0] for r in results]
    seq_times = [r[1] for r in results]
    par_times = [r[2] for r in results]
    speedups = [r[3] for r in results]
    efficiencies = [r[4] for r in results]

    # Plot: Execution Time
    plt.figure()
    plt.plot(sizes, seq_times, marker='o', label='Sequential')
    plt.plot(sizes, par_times, marker='o', label='Parallel')
    plt.xlabel('Input Size')
    plt.ylabel('Execution Time (s)')
    plt.title(f'Sequential vs Parallel Merge Sort (Threshold={threshold})')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(folder_name, "execution_time.png"))

    # Plot: Speedup
    plt.figure()
    plt.plot(sizes, speedups, marker='o', color='green')
    plt.xlabel('Input Size')
    plt.ylabel('Speedup (T1 / Tp)')
    plt.title(f'Speedup vs Input Size (Threshold={threshold})')
    plt.grid(True)
    plt.savefig(os.path.join(folder_name, "speedup.png"))

    # Plot: Efficiency
    plt.figure()
    plt.plot(sizes, efficiencies, marker='o', color='orange')
    plt.xlabel('Input Size')
    plt.ylabel('Efficiency (Speedup / Cores)')
    plt.title(f'Efficiency vs Input Size (Threshold={threshold})')
    plt.grid(True)
    plt.savefig(os.path.join(folder_name, "efficiency.png"))

    print(f"\n✅ All results saved inside: {folder_name}/")
