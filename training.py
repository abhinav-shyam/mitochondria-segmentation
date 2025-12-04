from unet import build_unet
from unet import dice_coefficient, iou_metric, binary_focal_loss, bce_dice_loss
import os
import cv2
from PIL import Image
import numpy as np
from matplotlib import pyplot as plt
from sklearn.model_selection import train_test_split
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.models import load_model

image_directory = 'generated_patches/train/images'
mask_directory = 'generated_patches/train/masks'

# PATCHES OF SIZE 256x256 HAVE BEEN GENERATED IN ABOVE FOLDERS BY patching.py

SIZE = 256
train_images = []  
train_masks = []  

# obtain training patches (images and masks) from the directories
images = os.listdir(image_directory)
for i, image_name in enumerate(images):    
    if image_name.lower().endswith('.tif'): 
        image = cv2.imread(os.path.join(image_directory, image_name), 0)    # read as grayscale
        train_images.append(np.array(image))

masks = os.listdir(mask_directory)
for i, mask_name in enumerate(masks):
    if mask_name.lower().endswith('.tif'):
        mask = cv2.imread(os.path.join(mask_directory, mask_name), 0)
        train_masks.append(np.array(mask))

train_images = np.expand_dims(np.array(train_images, dtype=np.float32) / 255.0, axis=3)
train_masks = np.expand_dims(np.array(train_masks, dtype=np.float32) / 255.0, axis=3)
# expand_dims adds channel dimension (batch_size, H, W, Channels=1)
train_masks  = np.round(train_masks).astype(np.float32)   # ensure masks are exactly 0.0 or 1.0

IMG_HEIGHT = train_images.shape[1]
IMG_WIDTH  = train_images.shape[2]
IMG_CHANNELS = train_images.shape[3]

# view 5 images, sanity check
# for i in range(5):
#     img_no = np.random.randint(0, len(train_images))
#     plt.figure(figsize=(7,4))
#     plt.subplot(1, 2, 1)
#     plt.imshow(train_images[img_no].reshape(256, 256), cmap='gray')
#     plt.subplot(1, 2, 2)
#     plt.imshow(train_masks[img_no].reshape(256, 256), cmap='gray')
#     plt.show()

model = build_unet(IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS)

test_val_images = []
test_val_masks = []

test_val_image_directory = 'generated_patches/test/images'
test_val_mask_directory = 'generated_patches/test/masks'

# obtain testing patches (images and masks) from the directories above
images = os.listdir(test_val_image_directory)
for i, image_name in enumerate(images):    
    if image_name.lower().endswith('.tif'): 
        image = cv2.imread(os.path.join(test_val_image_directory, image_name), 0)    # read as grayscale
        test_val_images.append(np.array(image))

masks = os.listdir(test_val_mask_directory)
for i, mask_name in enumerate(masks):
    if mask_name.lower().endswith('.tif'):
        mask = cv2.imread(os.path.join(test_val_mask_directory, mask_name), 0)
        test_val_masks.append(np.array(mask))

test_val_images = np.expand_dims(np.array(test_val_images, dtype=np.float32) / 255.0, axis=3)
test_val_masks = np.expand_dims(np.array(test_val_masks, dtype=np.float32) / 255.0, axis=3)
# expand_dims adds channel dimension (batch_size, H, W, Channels=1)
test_val_masks  = np.round(test_val_masks).astype(np.float32)

# Split the provided test set into a validation subset (20%) and a final test subset (80%).
X_test_final, X_val, y_test_final, y_val = train_test_split(
    test_val_images, test_val_masks, 
    test_size=0.20,            # 20% validation
    random_state=42,
    shuffle=True
)

X_train, y_train = train_images, train_masks

# Callbacks: EarlyStopping and ModelCheckpoint to save the best model file.
early_stop = EarlyStopping(monitor='val_loss', patience=8, restore_best_weights=True)
# early stopping when validation loss doesnt improve for 8 consecutive epochs
checkpoint = ModelCheckpoint(
    'best_mitochondria_model.h5',   # save best model
    monitor='val_loss',
    save_best_only=True,
    verbose=1
)

history = model.fit(
    X_train, y_train,
    batch_size=16,
    epochs=20,
    validation_data=(X_val, y_val),
    callbacks=[early_stop, checkpoint],
    shuffle=True,
    verbose=1
)

# save final model after training
model.save('mitochondria_test.hdf5')

# plot training and validation losses
loss = history.history['loss']
val_loss = history.history['val_loss']
epochs = range(1, len(loss) + 1)
plt.plot(epochs, loss, 'y', label='Training loss')
plt.plot(epochs, val_loss, 'r', label='Validation loss')
plt.title('Training and validation loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.show()

# evaluation (not the best model) on test set
results = model.evaluate(X_test_final, y_test_final, verbose=1)
for name, val in zip(model.metrics_names, results):
    print(f"{name:20s}: {val:.4f}")

# LOAD BEST MODEL
MODEL_PATH = 'best_mitochondria_model.h5'   # file to load  

best_model = load_model(
    MODEL_PATH,
    compile=True,
    custom_objects={
        "dice_coefficient": dice_coefficient,
        "iou_metric": iou_metric,
        "binary_focal_loss": binary_focal_loss,
        "bce_dice_loss": bce_dice_loss,
    }
)

results_best = best_model.evaluate(X_test_final, y_test_final, verbose=1)
print("\n=== EVALUATION OF best_mitochondria_model.h5 ===")
for name, val in zip(best_model.metrics_names, results_best):
    print(f"{name:20s}: {val:.4f}")

# X_test_final: (N, H, W, 1)   y_test_final: (N, H, W, 1)
preds = best_model.predict(X_test_final, batch_size=8)
# ensure shape (N, H, W)
preds = np.squeeze(preds, axis=-1)          
gt = np.squeeze(y_test_final, axis=-1)      
imgs = np.squeeze(X_test_final, axis=-1)   

THRESH = 0.5
# binarize predicitons
preds_bin = (preds >= THRESH).astype(np.uint8)

def iou_harddice_score(y_true_bin, y_pred_bin):
    # Computes BOTH IoU (Jaccard Index) and Dice Coefficient for binarized masks.

    intersection = np.logical_and(y_true_bin, y_pred_bin).sum()
    union = np.logical_or(y_true_bin, y_pred_bin).sum()

    # Avoid division by zero
    if union == 0:
        iou = 1.0
    else:
        iou = intersection / union

    # Dice coefficient (F1-score for segmentation)
    if (y_true_bin.sum() + y_pred_bin.sum()) == 0:
        dice = 1.0
    else:
        dice = (2.0 * intersection) / (y_true_bin.sum() + y_pred_bin.sum())

    return iou, dice

np.random.seed(42)
N = imgs.shape[0]
N_SHOW = 5                                  # number of examples to display
indices = np.random.choice(N, N_SHOW, replace=False)

# PLOTTING
fig, axes = plt.subplots(N_SHOW, 2, figsize=(10, 4 * N_SHOW))

for row, idx in enumerate(indices):
    img = imgs[idx]           # (H,W), values in [0,1] if you normalized earlier
    gt_mask = (gt[idx] > 0.5).astype(np.uint8)
    pred_mask = preds_bin[idx].astype(np.uint8)
    iou, dice = iou_harddice_score(gt_mask, pred_mask)

    # Left: original image
    ax0 = axes[row, 0]
    ax0.imshow(img, cmap='gray')
    ax0.set_title(f'Patch #{idx} — Original')
    ax0.axis('off')

    # Right: overlay visualization
    # base RGB image from grayscale
    base = np.stack([img, img, img], axis=-1)  # (H,W,3)
    overlay = base.copy()

    # Colors (R,G,B) for pred and gt
    color_pred = np.array([1.0, 0.0, 0.0])   # red
    color_gt   = np.array([0.0, 1.0, 0.0])   # green
    color_both = np.array([1.0, 1.0, 0.0])   # yellow (overlap)

    # boolean masks
    pred_bool = pred_mask.astype(bool)
    gt_bool   = gt_mask.astype(bool)
    both_bool = np.logical_and(pred_bool, gt_bool)
    only_pred = np.logical_and(pred_bool, np.logical_not(gt_bool))
    only_gt   = np.logical_and(gt_bool, np.logical_not(pred_bool))

    # apply colors with alpha blending
    alpha = 0.6
    overlay[only_pred] = overlay[only_pred] * (1 - alpha) + color_pred * alpha
    overlay[only_gt]   = overlay[only_gt]   * (1 - alpha) + color_gt * alpha
    overlay[both_bool] = overlay[both_bool] * (1 - alpha) + color_both * alpha

    ax1 = axes[row, 1]
    ax1.imshow(overlay, vmin=0, vmax=1)
    ax1.set_title(f'Patch #{idx} — GT (green) / Pred (red) — IoU: {iou:.3f}')
    ax1.axis('off')

plt.tight_layout()
plt.show()