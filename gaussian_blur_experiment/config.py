# config.py
IMAGE_SIZES = [512, 1024, 2048, 4096, 8192, 16384, 24576]        # square images (HxW)
KERNEL_SIZES = [3, 5, 9]             # odd kernel widths
THREAD_COUNTS = [1, 2, 4, 8, 16]     # threads to test (1 = sequential baseline)
REPEATS = 5                          # runs to average
OUT_DIR = "results"                  # output directory for CSV + plots
RNG_SEED = 42
