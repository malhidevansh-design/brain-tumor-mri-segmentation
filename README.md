# Brain Tumor MRI Segmentation

A PyTorch project for segmenting tumor regions in brain MRI slices using a 2D U-Net. The pipeline pairs TIFF images with binary masks, splits slices by patient folder, trains a model, and generates visual predictions with Dice and intersection-over-union (IoU) scores.

## Project structure

```text
dataset.py          Image-mask pairing, patient splits, and PyTorch dataset
model.py            U-Net architecture
train.py            Training and validation
evaluate.py         Test-set evaluation and prediction visualizations
inspect_dataset.py  Dataset and ZIP inspection
verify_pairs.py     Image-mask pair checks
preprocess.py       Placeholder for future preprocessing
```

## Setup

Create and activate a Python virtual environment, then install dependencies.

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS or Linux
# source .venv/bin/activate
python -m pip install torch numpy pillow matplotlib tqdm
```

## Dataset

Place the extracted MRI dataset under `data/brain_mri_segmentation/Brain_MRI/`. Each patient folder should contain matching TIFF files, such as `slice.tif` and `slice_mask.tif`. Masks are converted to binary values and images are resized to 128 × 128.

Datasets and trained weights are excluded from this repository. Obtain the dataset from its original provider and follow its access and licensing requirements.

## Usage

```bash
python inspect_dataset.py
python verify_pairs.py
python dataset.py
python train.py
python evaluate.py
```

Training saves the best validation checkpoint to `saved_models/unet_brain_mri.pth`. Evaluation loads that checkpoint and saves up to ten examples in `outputs/predictions/`.

## Methods

The U-Net uses convolutional encoder and decoder blocks with skip connections. Training uses Adam, binary cross-entropy with logits, and Dice loss. The default split is 70% training, 15% validation, and 15% testing by patient folder, with a fixed random seed. Evaluation currently reports metrics on tumor-containing test slices only.

This project is intended for research and education. It has not been validated for clinical use.
