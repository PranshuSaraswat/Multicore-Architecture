# Gaussian Blur Parallelization Experiment  
### Multicore Architecture Project — Pranshu Saraswat

This project measures the performance of **sequential vs parallel Gaussian blur** on CPU cores to analyze the benefits and limits of parallelization.  
It forms part of the *Multicore Architecture* experiment series, alongside sorting algorithm speedup analysis.

---

## 📘 Objective
To evaluate **speedup** and **efficiency** of an image-processing task (Gaussian blur) across different:
- Image sizes: **512×512**, **1024×1024**, **2048×2048**
- Kernel sizes: **3×3**, **5×5**, **9×9**
- CPU cores: **1, 2, 4, 8, 16**

---

## 🧩 Project Structure

gaussian_blur_experiment/
│
├── main.py # Runs the full experiment (sequential + parallel)
├── blur_operations.py # Contains sequential and parallel Gaussian blur logic
├── utils.py # Helper functions (timing, Gaussian kernel)
├── config.py # Experiment configuration (sizes, cores, repeats)
├── analysis.py # Generates plots for speedup and efficiency
├── requirements.txt # Python dependencies
└── README.md # Documentation