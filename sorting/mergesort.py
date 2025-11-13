import multiprocessing
import random
import time
import csv
import matplotlib.pyplot as plt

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


if __name__ == "__main__":
    # You can experiment with these threshold values:
    threshold = 10_000   # Try 10_000, 50_000, 100_000, etc.
    sizes = [1_000, 10_000, 50_000, 100_000, 250_000, 500_000, 1_000_000, 2_000_000]
    results = []
    num_cores = multiprocessing.cpu_count()

    print(f"\nRunning on {num_cores} cores with threshold = {threshold}\n")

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

        speedup = seq_time / par_time
        efficiency = speedup / num_cores

        results.append([size, seq_time, par_time, speedup, efficiency])

        print(f"Size: {size:,}")
        print(f"Sequential: {seq_time:.2f}s | Parallel: {par_time:.2f}s | "
              f"Speedup: {speedup:.2f}x | Efficiency: {efficiency:.2f}")
        print("-" * 50)

    with open("threshold_experiment.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Size", "SeqTime", "ParTime", "Speedup", "Efficiency"])
        writer.writerows(results)

    print("\n✅ Results saved to threshold_experiment.csv")


