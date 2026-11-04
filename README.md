# 🚀 FMTD: Functional Multiple Tensor Decomposition
A pytorch software for functional multiple tensor decomposition

Copyright (c) 2026 by
Kunjing Yang, Libin Zheng and Minru Bai

This repository contains the  implementation of the paper:
> **Functional Multiple Tensor Decomposition for Higher-Dimensional Data Recovery**,  *Kunjing Yang, Libin Zheng and Minru Bai*

arXiv: [https://arxiv.org/abs/2511.09916](https://arxiv.org/abs/2511.09916)

[Copyright] 
See Copyright.txt

This project introduces a novel tensor decomposition method (multiple tensor decomposition) for high-order tensor analysis by leveraging Implicit Neural Representation (INR). The multiple tensor decomposition is a generalization of the Triple decomposition to arbitrary orders, allowing the factor tensors to have different short-edge lengths. 

**Key Contributions:**
1.  **FMTD Framework:** Decomposes high-order tensors via Implicit Neural Representation (INR), decoupling dimensions to capture intrinsic features.
2.  **Robust Tensor Completion (RTC):** Implements the **Proximal Alternating Least Squares (PALS)** algorithm within the FMTD framework to handle missing data and noise.
3.  **Point Cloud Upsampling (PCU):** Extends FMTD to 3D geometry processing for reconstructing dense geometric structures from sparse input.

**The framewrok of FMTD**
![结果展示](images/vis.png)

## 🛠️ Installation

We recommend using a virtual environment (e.g., conda) to manage dependencies.

### Prerequisites
- Python >= 3.8
- PyTorch: >= 2.4.1 (Tested on 2.4.1+cu121)
- CUDA: >= 12.1 (Runtime)

### Setup
1.  **Clone the repository:**
    ```bash
    git clone https://github.com/KunjingYang/FMTD-main.git
    cd FMTD-main
    ```

2.  **Install dependencies:**
    Ensure you have PyTorch installed (preferably with CUDA support), then install the remaining requirements:
    ```bash
    pip install -r requirements.txt
    ```

### For CPU-only Users (No GPU required):
If you do not have an NVIDIA GPU, you can install the CPU version of PyTorch directly:
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```
The code will automatically detect your device and run on the CPU if no GPU is available.

## 📂 Project Structure

The project directory is organized as follows:

```text
FMTD-main
├── data/                   # Directory to store input datasets (images, videos, point clouds)
├── images/                 # Directory for saving visualization results
├── output/                 # Directory where restoration results will be saved
├── FMTD_simulated_data.py  # [Simulation] Generates synthetic tensors to verify algorithm convergence 
│                           # and obtains factor tensors for multiple tensor decompositions.
├── FMTD_RTC_image.py       # [Image] Performs Robust Tensor Completion (RTC) for 3D color image data.
│                           # It handles tasks like image inpainting and denoising.
├── FMTD_RTC_video.py       # [Video] Applies FMTD for video completion, treating video as a 4th-order 
│                           # tensor for restoration and denoising tasks.
│── FMTD_PointCloud.py      # [3D] Implements point cloud upsampling, reconstructing dense geometric 
│                           # structures from sparse inputs using the FMTD framework.
├── model.py                # Core model definitions
├── utils.py                # Utility functions
├── requirements.txt        # Project dependencies
└── README.md               # Project documentation
```

## 💾 Data Preparation

Please organize your datasets in the `data/` directory.

## 🏃 Running the Experiments

To run a specific task, simply execute the corresponding script from the root directory.

**1. Image Inpainting / Denoising (RTC-Image)**
```bash
python FMTD_RTC_image.py
```
**2. Video Completion (RTC-Video)**
```bash
python FMTD_RTC_video.py
```
**3. Point Cloud Upsampling (PCU)**
```bash
python FMTD_PointCloud.py
```
**4. Simulation / Otain the factor tensors **
```bash
python FMTD_simulated_data.py
```
Note: This script randomly generates a 4th-order tensor X and outputs its factor tensors for the multiple tensor decomposition (U, V, W, R). This file does not correspond to the experiments in the manuscript. It is intended for users who only need to perform multiple tensor decomposition on a target tensor.


## 📝 Usage Examples
Taking `FMTD_RTC_image' as an example, here is a detailed introduction to the parameters that users can adjust.

| Argument | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `--data_path` | string | `data/pepper.jpg` | Path to the input image. |
| `--sr` | float | `0.4` | Sampling rate, ranging from 0 to 1 (e.g., 0.4 means 40%). |
| `--noise_level` | float | `0.2` | Noise level, used to simulate salt-and-pepper noisy environments. |
| `--ranks` | int list | `[12, 12, 16]` | Multiple ranks, requires three integers corresponding to  $ r_1, r_2, r_3 $ . |
| `--is_imshow` | int | `1` | Whether to display the image. `1` to show, `0` to hide. |
| `--is_save_mat` | int | `0` | Whether to save the result as a `.mat` file. `1` to save, `0` not to save. |

Here are some specific examples for running the code:

**1. Run with default parameters:**
Use the built-in default settings (processing pepper.jpg with a sampling rate of 0.4 and noise level of 0.2):
```bash
python FMTD_RTC_image.py
```
**2. Custom image and sampling rate:**
Specify flower.jpg for processing and increase the sampling rate to 0.6:
```bash
python FMTD_RTC_image.py --data_path data/flower.jpg --sr 0.6
```
**3. Adjust ranks and noise level:**
Set custom multiple ranks [10, 10, 14] and add a noise level of 0.1:
```bash
python FMTD_RTC_image.py --ranks 10 10 14 --noise_level 0.1
```
**4. Save results without displaying:**
If you are running the code on a server (without a display), you can turn off image visualization:
```bash
python FMTD_RTC_image.py --is_imshow 0 --is_save_mat 1
```

Different tasks may correspond to different parameters. Users can utilize the parameters provided in the code according to their specific needs.

## 📊 Expected Results
Upon completion, the output files (restored images, upsampled point clouds, and log files) will be saved in the output/ directory.
You can also monitor the algorithm's reconstruction process in real-time within the output/ directory.
![结果展示](images/color_image.png)
![结果展示](images/color_video.png)
![结果展示](images/point_cloud.png)

## Reference parameters
For each dataset, we test 3 sampling rates (`sr`) and 3 noise levels (`σ`), resulting in 18 experimental configurations in total.

| Dataset | sr (%) | σ (%) |   multiple rank   |  
|:------- |:------ |:----- |:----------------- |
| Pepper  |        | 20    |  (12, 12, 12)     |     
|         | 20     | 40    |  (10, 10, 16)     |      
|         |        | 60    |  (8, 6, 12)       |      
|         |        | 20    |  (12, 12, 16)     |       
|         | 40     | 40    |  (12, 12, 16)     |       
|         |        | 60    |  (12, 10, 14)     |       
|         |        | 20    |  (14, 14, 18)     |       
|         | 60     | 40    |  (14, 12, 16)     |      
|         |        | 60    |  (12, 10 ,16)     |       
| Flower  |        | 20    |  (6, 6, 12)       |      
|         | 20     | 40    |  (6, 6, 10)       |       
|         |        | 60    |  (4, 4, 6)        |         
|         |        | 20    |  (10, 10, 12)     |         
|         | 40     | 40    |  (8, 8 ,10)       |       
|         |        | 60    |  (4, 4, 8)        |       
|         |        | 20    |  (10, 10, 16)     |        
|         | 60     | 40    |  (8, 8 ,12)       |       
|         |        | 60    |  (6, 6, 8)        |  
|:------- |:------ |:----- |:----------------- | 
|   Man   | 20     |       |  (8, 8, 8, 8)     |     
|         | 40     |       |  (9, 9, 9, 9)     |            
|         | 60     |       | (10, 10, 10, 10)  |             
|  Ocean  | 20     |       |  (7, 7, 7, 7)     |             
|         | 40     |       |  (8, 8, 8, 8)     |             
|         | 60     |       |  (9, 9, 9, 9)     |  
|:------- |:------ |:----- |:----------------- |
|   ball  | 10     |       |     (4, 4, 4)     |     
|   star  | 10     |       |     (4, 4, 4)     |            
|  heart  |  5     |       |     (4, 4, 4)     | 




## 📝 Citation
If you use this code for your research, please cite:

```bibtex
@misc{yang2026fmt,
  title={Functional Multiple Tensor Decomposition for Higher-Dimensional Data Recovery},
  author={Yang, Kunjing, Libin Zheng and Minru Bai},
  year={},
  eprint={2511.09916},
  archivePrefix={arXiv},
  primaryClass={cs.CV}
}
```