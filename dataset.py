from pathlib import Path
import random

from PIL import Image
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


PROJECT_DIR = Path(__file__).parent
DATASET_DIR = PROJECT_DIR / "data" / "brain_mri_segmentation" / "Brain_MRI"


def collect_image_mask_pairs(dataset_dir):
    """
    Finds every tumor mask file and matches it with its MRI image.
    Example:
    image: TCGA_CS_4942_19970222_4.tif
    mask:  TCGA_CS_4942_19970222_4_mask.tif
    """

    mask_files = sorted(dataset_dir.rglob("*_mask.tif"))

    pairs = []

    for mask_path in mask_files:
        image_path = mask_path.with_name(mask_path.name.replace("_mask.tif", ".tif"))

        if image_path.exists():
            pairs.append((image_path, mask_path))

    return pairs


def split_by_patient(pairs, train_ratio=0.70, val_ratio=0.15, seed=42):
    """
    Splits data by patient folder, not randomly by image.

    This matters because slices from the same patient should not appear
    in both training and testing.
    """

    random.seed(seed)

    patient_to_pairs = {}

    for image_path, mask_path in pairs:
        patient_id = image_path.parent.name

        if patient_id not in patient_to_pairs:
            patient_to_pairs[patient_id] = []

        patient_to_pairs[patient_id].append((image_path, mask_path))

    patient_ids = list(patient_to_pairs.keys())
    random.shuffle(patient_ids)

    total_patients = len(patient_ids)

    train_end = int(total_patients * train_ratio)
    val_end = int(total_patients * (train_ratio + val_ratio))

    train_patients = patient_ids[:train_end]
    val_patients = patient_ids[train_end:val_end]
    test_patients = patient_ids[val_end:]

    train_pairs = []
    val_pairs = []
    test_pairs = []

    for patient_id in train_patients:
        train_pairs.extend(patient_to_pairs[patient_id])

    for patient_id in val_patients:
        val_pairs.extend(patient_to_pairs[patient_id])

    for patient_id in test_patients:
        test_pairs.extend(patient_to_pairs[patient_id])

    return train_pairs, val_pairs, test_pairs


class BrainMRISegmentationDataset(Dataset):
    """
    PyTorch dataset for brain MRI tumor segmentation.

    Each item returns:
    image tensor: shape [1, H, W]
    mask tensor:  shape [1, H, W]
    """

    def __init__(self, image_mask_pairs, image_size=(128, 128)):
        self.image_mask_pairs = image_mask_pairs
        self.image_size = image_size

    def __len__(self):
        return len(self.image_mask_pairs)

    def __getitem__(self, index):
        image_path, mask_path = self.image_mask_pairs[index]

        # Open image and mask as grayscale
        image = Image.open(image_path).convert("L")
        mask = Image.open(mask_path).convert("L")

        # Resize both.
        # Image uses normal resizing.
        # Mask uses nearest-neighbor resizing so mask labels stay clean.
        image = image.resize(self.image_size)
        mask = mask.resize(self.image_size, resample=Image.Resampling.NEAREST)

        # Convert to NumPy arrays
        image_array = np.array(image, dtype=np.float32)
        mask_array = np.array(mask, dtype=np.float32)

        # Scale image pixels from 0-255 to 0-1
        image_array = image_array / 255.0

        # Convert mask to binary:
        # 0 = background
        # 1 = tumor
        mask_array = (mask_array > 0).astype(np.float32)

        # Add channel dimension:
        # [H, W] becomes [1, H, W]
        image_tensor = torch.tensor(image_array).unsqueeze(0)
        mask_tensor = torch.tensor(mask_array).unsqueeze(0)

        return image_tensor, mask_tensor


if __name__ == "__main__":
    pairs = collect_image_mask_pairs(DATASET_DIR)

    print("Total image-mask pairs:", len(pairs))

    train_pairs, val_pairs, test_pairs = split_by_patient(pairs)

    print("Training pairs:", len(train_pairs))
    print("Validation pairs:", len(val_pairs))
    print("Testing pairs:", len(test_pairs))

    train_dataset = BrainMRISegmentationDataset(train_pairs)

    train_loader = DataLoader(
        train_dataset,
        batch_size=8,
        shuffle=True
    )

    images, masks = next(iter(train_loader))

    print("Image batch shape:", images.shape)
    print("Mask batch shape:", masks.shape)
    print("Image pixel range:", images.min().item(), "to", images.max().item())
    print("Mask values:", torch.unique(masks))
    print("Dataset loading worked.")