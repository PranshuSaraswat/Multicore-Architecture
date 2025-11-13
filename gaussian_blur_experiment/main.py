# main.py
"""
Entrypoint: runs the experiment and produces plots.
Usage: python main.py
"""
from experiment import run_opencv_thread_experiment
from plotting import plot_all

def main():
    df = run_opencv_thread_experiment()
    plot_all(df)

if __name__ == "__main__":
    main()
