import os
import cv2
import numpy as np
from tqdm import tqdm

PATCH_SIZE = 256
INPUT_DIR = "./"   
OUTPUT_DIR = "generated_patches"  # new directory for saving the patches
os.makedirs(OUTPUT_DIR, exist_ok=True)

os.makedirs(f"{OUTPUT_DIR}/train/images", exist_ok=True)
os.makedirs(f"{OUTPUT_DIR}/train/masks", exist_ok=True)
os.makedirs(f"{OUTPUT_DIR}/test/images", exist_ok=True)
os.makedirs(f"{OUTPUT_DIR}/test/masks", exist_ok=True)

def create_patches(img_path, mask_path, split):
    # split will be either 'train' or 'test'

    img = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
    mask = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)

    h, w = img.shape[:2]

    count = 0      # patch number for each image
    # img size = 1024x768, patch size = 256x256, no of patches = 12 per image

    for y in range(0, h, PATCH_SIZE):
        for x in range(0, w, PATCH_SIZE):

            # extract patch
            img_patch = img[y:y+PATCH_SIZE, x:x+PATCH_SIZE]
            mask_patch = mask[y:y+PATCH_SIZE, x:x+PATCH_SIZE]

            patch_name = f"{os.path.splitext(os.path.basename(img_path))[0]}_{count}.tif"
            # say image path is train/data/train10.tif, the above line takes the basename train10.tif, splits it into train10 and .tif, takes train10, and adds train10_count.tif

            cv2.imwrite(f"{OUTPUT_DIR}/{split}/images/{patch_name}", img_patch)
            cv2.imwrite(f"{OUTPUT_DIR}/{split}/masks/{patch_name}", mask_patch)

            count += 1    # increment patch number

    return count

def run_patching(split):
    # split = 'train' or 'test'

    img_dir = os.path.join(INPUT_DIR, split, "data")
    mask_dir = os.path.join(INPUT_DIR, split, "label")

    img_files = sorted([f for f in os.listdir(img_dir) if f.endswith(".tif")])
    mask_files = sorted([f for f in os.listdir(mask_dir) if f.endswith(".tif")])

    total_patches = 0

    for img_name, mask_name in tqdm(zip(img_files, mask_files), total=len(img_files)):
        img_path = os.path.join(img_dir, img_name)
        mask_path = os.path.join(mask_dir, mask_name)

        n = create_patches(img_path, mask_path, split)
        total_patches += n

    print(f"Finished {split}: {total_patches} patches created.")

run_patching("train")
run_patching("test")

print("\nAll patches created successfully!")
print(f"Saved inside: {OUTPUT_DIR}/")






