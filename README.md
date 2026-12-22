# WQF7009 Assignment 3: XAI on chest X-ray data

Pneumonia classification with three models, explained with two XAI methods. The code structure follows Assignment 2 (https://github.com/TanPH-UM/WQF7009-Assignment-2).

## Setup
Activate your Python environment, then install the packages:
```
pip install -r requirements.txt
```
For GPU use on Windows, install the CUDA build of PyTorch from https://pytorch.org/get-started/locally/.

## Run
Open `chest_xray_xai.ipynb` and run all cells.
The notebook downloads the dataset with `kagglehub` (https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia, version 2) and copies `train`, `test` and `val` into `data/chest_xray`.

## Trained models
The results in the report come from the trained models `vgg16_chest_xray.pt`, `resnet18_chest_xray.pt` and `densenet121_chest_xray.pt` (seed `26062857`).
Download them from the [Releases](https://github.com/TanPH-UM/WQF7009-Assignment-3/releases) page and place them in the repository root.
The notebook then loads them instead of training.

## Train from scratch
Delete or leave out the model files, then run all cells.
The notebook trains new models and saves them in the repository root.
To train different models, change `SEED` in the first code cell.
New models give results that differ from the report, even with the same seed, because GPU training is not fully deterministic.
