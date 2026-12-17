from pathlib import Path
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt


PROJECT_DIR = Path(__file__).parent
DATASET_DIR = PROJECT_DIR / "data" / "brain_mri_segmentation" / "Brain_MRI"
OUTPUT_DIR = PROJECT_DIR / "outputs"

OUTPUT_DIR.mkdir(exist_ok=True)


# Find all mask files
mask_files = sorted(DATASET_DIR.rglob("*_mask.tif"))

print("Dataset folder:", DATASET_DIR)
print("Total mask files found:", len(mask_files))


# Check that every mask has a matching MRI image
missing_images = []
image_mask_pairs = []

for mask_path in mask_files:
    image_path = mask_path.with_name(mask_path.name.replace("_mask.tif", ".tif"))

    if image_path.exists():
        image_mask_pairs.append((image_path, mask_path))
    else:
        missing_images.append((image_path, mask_path))


print("Valid image-mask pairs:", len(image_mask_pairs))
print("Missing image files:", len(missing_images))


if missing_images:
    print("\nExamples of missing image files:")
    for image_path, mask_path in missing_images[:10]:
        print("Missing image:", image_path)
        print("Mask:", mask_path)


# Count how many masks actually contain tumor pixels
tumor_masks = 0
empty_masks = 0

for image_path, mask_path in image_mask_pairs:
    mask = Image.open(mask_path).convert("L")
    mask_array = np.array(mask)

    if mask_array.max() > 0:
        tumor_masks += 1
    else:
        empty_masks += 1


print("Masks with tumor pixels:", tumor_masks)
print("Empty masks / no tumor pixels:", empty_masks)


# Find one example where the mask actually has tumor pixels
example_image_path = None
example_mask_path = None

for image_path, mask_path in image_mask_pairs:
    mask = Image.open(mask_path).convert("L")
    mask_array = np.array(mask)

    if mask_array.max() > 0:
        example_image_path = image_path
        example_mask_path = mask_path
        break


# Save one example image and mask preview
if example_image_path is not None:
    image = Image.open(example_image_path).convert("L")
    mask = Image.open(example_mask_path).convert("L")

    plt.figure(figsize=(8, 4))

    plt.subplot(1, 2, 1)
    plt.imshow(image, cmap="gray")
    plt.title("MRI Image")
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.imshow(mask, cmap="gray")
    plt.title("Tumor Mask")
    plt.axis("off")

    preview_path = OUTPUT_DIR / "sample_image_mask_pair.png"
    plt.savefig(preview_path, bbox_inches="tight")
    plt.close()

    print("Saved preview image to:", preview_path)
else:
    print("No tumor-containing mask found for preview.")


print("Verification complete.")