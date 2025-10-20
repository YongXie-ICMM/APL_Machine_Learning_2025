# APL Machine Learning 2025 — Experimental Codes and Data

This repository contains all experimental scripts, data, and trained models associated with our **APL Machine Learning (2025)** paper:  
**"Building an affordable self-driving lab: Practical machine learning experiments for physics education using Internet-of-Things."**  
Published in *APL Machine Learning*, Vol. 3 (2025).  
👉 DOI: [10.1063/5.0283529](https://doi.org/10.1063/5.0283529)

Associated open-access dataset is available at Zenodo:  
👉 [10.5281/zenodo.16944622](https://doi.org/10.5281/zenodo.16944622)

---

## 📁 Repository Structure

```
APL_Machine_Learning_2025/
│
├── scripts/
│   ├── 1.Traversal_algorithm.py         # Full traversal search algorithm for LED configuration
│   ├── 2.Bayesian_algorithm.py          # Bayesian optimization algorithm for efficient LED tuning
│   ├── 3.1.Single_LED_measure.py        # Measurement routine for individual LED data collection
│   ├── 3.2.Generate_traindata.py        # Script to generate training dataset from measured spectra
│   ├── 3.3.Train_CNN.py                 # CNN model training using prepared data
│   └── 3.4.Predict_CNN.py               # Model inference and performance evaluation
│
├── data/
│   └── LED_measured.csv                 # Experimentally measured LED dataset
│
├── models/
│   └── 1118_8LED.pth                    # Pretrained CNN model weights
│
└── README.md                            # Project documentation
```

---

## ⚙️ Requirements

The code was tested with:

- **Python:** 3.9 or higher  
- **Required libraries:**
  ```bash
  numpy
  pandas
  torch
  torchvision
  scikit-learn
  matplotlib
  ```
Install all dependencies with:
```bash
pip install -r requirements.txt
```

---

## 🚀 Usage Guide

### Step 1. LED Measurement
Collect LED spectra or electrical data:
```bash
python scripts/3.1.Single_LED_measure.py
```

### Step 2. Generate Training Data
Convert measured data to training format:
```bash
python scripts/3.2.Generate_traindata.py
```

### Step 3. Train CNN Model
Train the convolutional neural network:
```bash
python scripts/3.3.Train_CNN.py
```

### Step 4. Predict LED Properties
Run inference using a pretrained model:
```bash
python scripts/3.4.Predict_CNN.py
```

### Step 5. Compare Algorithms
Evaluate optimization strategies:
```bash
python scripts/1.Traversal_algorithm.py
python scripts/2.Bayesian_algorithm.py
```

---

## 🧠 Project Summary

This work demonstrates how **machine learning accelerates experimental discovery** in optoelectronics.  
It integrates:

- **Automated data acquisition** of LED spectral/electrical properties  
- **Data-driven modeling** using CNNs  
- **Bayesian optimization** for efficient parameter exploration  

The approach enables rapid prediction of LED performance and optimization of experimental design.

---

## 🧾 Citation

If you use this repository, please cite:

> Liu, Y., Lei, Q., He, X., Xue, Y., He, K., Yang, H., Wang, Y., Zhang, X., Yang, L., Zhou, Y., Hu, R., & Xie, Y. (2025).  
> *Building an affordable self-driving lab: Practical machine learning experiments for physics education using Internet-of-Things.*  
> *APL Machine Learning*, 3, 000000. [https://doi.org/10.1063/5.0283529](https://doi.org/10.1063/5.0283529)

Dataset: [https://doi.org/10.5281/zenodo.16944622](https://doi.org/10.5281/zenodo.16944622)

---

## 📬 Contact

**Dr. Yong Xie**  
Institute of Materials Science of Madrid (ICMM-CSIC)  
📧 yxie@xidian.edu.cn | xieyong.nwpu@gmail.com

---

© 2025 Yong Xie — All rights reserved.  
This repository is shared for academic and research purposes only.
