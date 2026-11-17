# Segmentation-Guided Multi-Task Diffusion Network for NSCLC Staging and Histological Subtyping with Interpretable Radiological Marker Discovery
[![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.6-orange?logo=pytorch)](https://pytorch.org/)
[![CUDA](https://img.shields.io/badge/CUDA-12.2-green?logo=nvidia)](https://developer.nvidia.com/cuda-12-2-0-download-archive/)



This is the official PyTorch implementation of the paper **Segmentation-Guided Multi-Task Diffusion Network for NSCLC Staging and Histological Subtyping with Interpretable Radiological Marker Discovery**.

<p align="center">
  <img src="fig/net.png" alt="Loadding" width="95%">
  <br>
  <em>Figure 1: Overview framework of the proposed Segmentation-Guided Multi-Task Diffusion Network (SIMD-Net).</em>
</p>

## 🎨 ToDo
- ~~Training code for the proposed SIMD-Net release.~~
- Pre-trained weights release.
- Evaluation pipeline release.


## 🚀 Installation
```
# Clone this code repository
git clone at https://github.com/li20266/SIMD-Net.git

# Setup the environment
conda create -n SIMDNet python=3.10

conda activate SIMDNet

pip install -r requirements.txt
```

## 🎓️ Training 
### SIMD-Net

```
# SIMD-Net
python ./Train_SIMD.py
```
**Note:**  
1. All training images should be normalized to `[-1, 1]`.  
2. Upload the processed data set to `./data/train`, `./data/val`, and `./data/test`.
3. Save the pre-trained weights to `./checkpoints/epoch_best`.
4. Please ensure that your GPU has at least 40GB of memory available to support the complete training process.



## 🎯 Evaluation
Evaluation and statistical analysis of multi-task prediction performance.

```
python Evaluate.py
```

## 🔍 Pretrained Models
Pre-trained checkpoints will be provided at: `./checkpoints/epoch_best/`.

## 🧪 File Structure
```
SIMD-Net
├── checkpoints                        # The path for saving model weights   
│   ├── epoch_0                      
│   ├── epoch_1                
│   └── ...     
├── data                               # Training data                 
│   ├── train
│   │   └── R01-140_3_adc
│   │       ├── ct.nii.gz                
│   │       └── mask.nii.gz       
│   ├── val                            # Validation data  
│   │   └── ...
│   └── test                           # Testing data  
│   │   └── ...
├── DataLoader
│   ├── loader_3D.py                   # Data loader for SIMD-Net
│   └── loader_utils.py                # Utility functions for data loading
├── model
│   ├── SIMD_Net.py                    # Full implementation of the SIMD-Net
│   ├── diffuse_pipeline.py            # Diffusion process implementation
│   └── model_utils.py                 # Utility functions for the SIMD-Net
├── Train_SIMD.py                      # Training script for the SIMD-Net
├── config.py                          # Configuration file for training parameters
├── requirements.txt                   # Required packages for SIMD-Net
└── utils.py                           # Training utility functions
```


## 💡 Acknowledgements
Gratitude to these foundational repositories: 

1. [DLD](https://github.com/SenyuHou/DLD). 
2. [DiffMIC-v2](https://github.com/scott-yjyang/DiffMICv2).
