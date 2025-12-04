# Microscopy-Based Mitochondria Segmentation using U-Net

An end-to-end deep learning pipeline for semantic segmentation of mitochondria in microscopy images using a custom U-Net architecture.

## Project Overview

This project implements a complete computer vision pipeline for identifying and segmenting mitochondria in cellular microscopy images. The system uses a U-Net convolutional neural network to produce pixel-level mask predictions, enabling precise mitochondria identification in cells.

### Dataset

This project uses the **Electron Microscopy Dataset** from Kaggle:  
[https://www.kaggle.com/datasets/dat0chin/electron-microscopy-dataset/data](https://www.kaggle.com/datasets/dat0chin/electron-microscopy-dataset/data)

## Key Features

- **Automated Image Patching**: Splits large microscopy images into 256×256 patches for efficient training
- **U-Net Architecture**: Custom implementation with skip connections for precise segmentation
- **Advanced Loss Functions**: Binary focal loss and combined BCE+Dice loss for handling class imbalance
- **Comprehensive Metrics**: Dice coefficient and IoU (Intersection over Union) for evaluation
- **Visual Evaluation**: Side-by-side comparison of ground truth vs predicted masks with color-coded overlays

## Project Structure

```
.
├── patching.py          # Image and mask patch generation
├── unet.py             # U-Net model architecture and custom loss functions
├── training.py         # Model training, evaluation, and visualization
├── train/              # Training data directory
│   ├── data/          # Original training images (.tif)
│   └── label/         # Ground truth masks (.tif)
├── test/              # Test data directory
│   ├── data/          # Original test images (.tif)
│   └── label/         # Ground truth masks (.tif)
└── generated_patches/ # Auto-generated patch directory
    ├── train/
    └── test/
```

## Installation

### Prerequisites

- Python 3.7+
- CUDA-capable GPU (recommended)

### Required Libraries

```bash
pip install tensorflow opencv-python numpy matplotlib scikit-learn tqdm pillow
```

## Usage

### 1. Data Preparation

Place your microscopy images and corresponding masks in the following structure:

```
train/data/    # Training images (.tif)
train/label/   # Training masks (.tif)
test/data/     # Test images (.tif)
test/label/    # Test masks (.tif)
```

### 2. Generate Patches

```bash
python patching.py
```

This will create 256×256 patches from your images and save them in `generated_patches/`.

### 3. Train the Model

```bash
python training.py
```

The script will:

- Load patches and normalize pixel values
- Split test data into validation (20%) and final test (80%) sets
- Train the U-Net model with early stopping
- Save the best model as `best_mitochondria_model.h5`
- Generate evaluation metrics and visualizations

## Model Architecture

**U-Net with the following specifications:**

- **Input**: 256×256×1 grayscale images
- **Encoder**: 4 downsampling blocks (16, 32, 64, 128 filters)
- **Bottleneck**: 256 filters
- **Decoder**: 4 upsampling blocks with skip connections
- **Output**: Sigmoid activation for binary segmentation
- **Optimizer**: Adam (learning rate: 1e-3)
- **Loss Function**: Binary focal loss (default) or BCE+Dice loss

## Training Configuration

- **Patch Size**: 256×256 pixels
- **Batch Size**: 16
- **Epochs**: 20 (with early stopping, patience=8)
- **Validation Split**: 20% of test data
- **Data Augmentation**: Shuffle enabled
- **Callbacks**:
  - Early stopping on validation loss
  - Model checkpoint (saves best model)

## Evaluation Metrics

The model is evaluated using:

- **Dice Coefficient**: Measures overlap between predicted and ground truth masks
- **IoU (Jaccard Index)**: Intersection over Union score
- **Binary Focal Loss**: Handles class imbalance in segmentation

### Visualization

The training script generates:

1. **Training curves**: Loss vs epochs for training and validation
2. **Prediction overlays**:
   - Green: Ground truth only
   - Red: Prediction only
   - Yellow: Overlap (correct prediction)

## Output Files

- `best_mitochondria_model.h5`: Best model based on validation loss
- `mitochondria_test.hdf5`: Final trained model after all epochs
- `generated_patches/`: Directory containing all image patches

## Customization

### Adjusting Patch Size

Edit `PATCH_SIZE` in `patching.py`:

```python
PATCH_SIZE = 256  # Change to desired size
```

### Switching Loss Functions

In `unet.py`, toggle between focal loss and BCE+Dice:

```python
# OPTION 1: FOCAL LOSS
loss=binary_focal_loss,
# OPTION 2: BCE + DICE LOSS
# loss=bce_dice_loss,
```

### Modifying Network Depth

Adjust the number of filters in each layer in `build_unet()` function.

## Annotation

Ground truth masks were annotated using **Roboflow**, providing precise pixel-level labels for mitochondria boundaries.

## Technical Details

- **Image Format**: TIFF (.tif) files for high-quality microscopy data
- **Normalization**: Pixel values scaled to [0, 1]
- **Mask Binarization**: Thresholded at 0.5 for final predictions
- **Skip Connections**: Preserve spatial information during upsampling
- **Dropout Layers**: Prevent overfitting (rates: 0.1-0.3)

## Results

The model outputs:

- Per-patch IoU and Dice scores
- Overall test set metrics
- Visual comparisons of predictions vs ground truth

## Contributing

Feel free to open issues or submit pull requests for improvements!

## License

This project is open source and available for educational purposes.

## Acknowledgments

- Ground truth annotation performed using Roboflow
- U-Net architecture inspired by Ronneberger et al. (2015)
- Microscopy dataset for mitochondria segmentation

---

**Author**: Abhinav Shyam
**Date**: 30 Nov 2025  
**Framework**: TensorFlow/Keras  
**Application**: Biomedical Image Segmentation
