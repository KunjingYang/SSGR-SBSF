# 🚀 SSGR-SBSF: Spectral Super-Resolution Guided Registration for Hyperspectral and Multispectral Blind Fusion
A MATLAB + pytorch code for Hyperspectral and Multispectral images registration and blind fusion.

Copyright (c) 2026 by
Kunjing Yang, Libin Zheng, Minru Bai, Ting Lu and Leyuan Fang

This repository contains the  implementation of the paper:
> **Spectral Super-Resolution Guided Registration for Hyperspectral and Multispectral Blind Fusion**,  *Kunjing Yang, Libin Zheng, Minru Bai, Ting Lu and Leyuan Fang*

arXiv: [https://arxiv.org/abs/2506.20293](https://arxiv.org/abs/2506.20293)



## 🛠️ Installation

We recommend using a virtual environment (e.g., conda) to manage dependencies.

### Prerequisites
- Python >= 3.8
- PyTorch: >= 2.4.1 (Tested on 2.4.1+cu121)
- CUDA: >= 12.1 (Runtime)



## 🏃 Running the Experiments

To reproduce our experiments, follow these three steps:

1. Run `Generate_unregistered_HSI.m` in MATLAB to generate the unregistered HSI, which will be saved as `Pavia_HSI.mat`.
2. Execute `SSGR.py` with PyTorch. You need to manually select either the Pavia or CAVE dataset. Upon successful execution, `RHSI_CNN.mat` will be obtained, corresponding to the HR-HSI reconstructed by MSI super-resolution.
3. Finally, run `SBSF_Pavia` or `SBSF_CAVE` in MATLAB to get the final blind fusion results.




## 📝 Citation
If you use this code for your research, please cite:

```bibtex
@misc{yang2026,
  title={Spectral Super-Resolution Guided Registration for Hyperspectral and Multispectral Blind Fusion},
  author={Yang, Kunjing, Libin Zheng, Minru Bai, Ting Lu and Leyuan Fang},
  year={},
  eprint={2506.20293},
  archivePrefix={arXiv},
  primaryClass={cs.CV}
}
```