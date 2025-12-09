# 📚 Improved ConvNeXt-Tiny

This folder contains work for the implementation of the Improved ConvNeXt-Tiny model from the paper "An Efficient Medical Image Classification Method Based on a Lightweight Improved ConvNeXt-Tiny Architecture" (https://arxiv.org/pdf/2508.11532) from scratch using TensorFlow and Keras. The model is tested on a brain Tumor MRI dataset (https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset/data).

## 📁 Repository Layout 

```
Improved ConvNeXt-Tiny/
├── images/
├── README.md
├── evaluate.py
├── feature_smoothing_loss.py
├── icnt.py
├── main.py
└── requirements.txt
```

- `evaluate.py` - This contains functions used to evaluate the models including plotting functions, compute predictions function, and evaluate test set functions.
- `feature_smoothing_loss.py` — This contains the class implementation for the Feature Smoothing Loss mentioned in the original paper, used as an auxiliary loss.
- `icnt.py` — This contains the class implementation of the ICN-T model and a HyperModel used to build the model for hyperparameter tuning.
- `main.py` — This contains the script that runs the program including hyperparameter tuning, model training, and model evaluation.

## Getting Started

### Prerequisites

You will need at least 1 GPU (and CUDA installed) to run the model training, else it will take a very long time to run. This code was ran in Google Colab, but Kaggle works and offers 30 hours of free GPU access at the time of writing.

## 🧠 Step 1 — Download the brain tumor dataset

The dataset can be installed from https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset/data.


## 🛠️ Step 2 — Install dependencies
The requirements.txt contains the packages required for this project.

To install the dependencies, run
```bash
cd /current/project/directory
pip install -r requirements.txt
```

## 🔍 Step 3 — Local variables and path modifications

Modify any path within the code to your desired directory. If not using Google Colab, you will need to remove the Google Colab codes in line 12-13 in main.py and update the data directory and checkpoint directory accordingly.

## 🛠️ Step 4 — Run project
To run the project, run
```bash
cd /current/project/directory
python main.py
```

## Results
The model achieved a surprising 98.21% test accuracy using the hyperparameters:
- Freeze Stages: 0
- Dropout: 0.4
- Learning Rate: 3.30e-05
- Reduction ratio: 8

where the freeze stages is the number of stage blocks to freeze in the backbone ConvNeXt-Tiny model, and reduction ratio reduces the connection of the fully connected layers to reduce the computational overhead. It results in ROC-AUC score of close to 1 across all classes and mostly correctly identify al classes.

![ROC Curve](./images/roc_auc%20curve.png)

![ROC Curve](./images/confusion%20matrix.png)

## Acknowledgement / Citation
This repository is an implementation from scratch of the ideas presented in:

> **An Efficient Medical Image Classification Method Based on a
Lightweight Improved ConvNeXt-Tiny Architecture**  
> arXiv:2508.11532

If you use this code in your research, please cite the original paper:

```bibtex
@misc{xia2025efficientmedicalimageclassification,
    title={An Efficient Medical Image Classification Method Based on a Lightweight Improved ConvNeXt-Tiny Architecture}, 
    author={Jingsong Xia and Yue Yin and Xiuhan Li},
    year={2025},
    eprint={2508.11532},
    archivePrefix={arXiv},
    primaryClass={cs.CV},
    url={https://arxiv.org/abs/2508.11532}, 
}