from pathlib import Path

import torch
import matplotlib.pyplot as plt
import numpy as np
from torch.utils.data import DataLoader

from dataset import (
    DATASET_DIR,
    collect_image_mask_pairs,
    split_by_patient,
    BrainMRISegmentationDataset
)

from model import UNet


PROJECT_DIR = Path(__file__).parent
MODEL_PATH = PROJECT_DIR / "saved_models" / "unet_brain_mri.pth"
OUTPUT_DIR = PROJECT_DIR / "outputs" / "predictions"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def dice_score(pred_mask, true_mask, smooth=1e-6):
    pred_mask = pred_mask.view(-1)
    true_mask = true_mask.view(-1)

    intersection = (pred_mask * true_mask).sum()
    total = pred_mask.sum() + true_mask.sum()

    dice = (2 * intersection + smooth) / (total + smooth)

    return dice.item()


def iou_score(pred_mask, true_mask, smooth=1e-6):
    pred_mask = pred_mask.view(-1)
    true_mask = true_mask.view(-1)

    intersection = (pred_mask * true_mask).sum()
    union = pred_mask.sum() + true_mask.sum() - intersection

    iou = (intersection + smooth) / (union + smooth)

    return iou.item()


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # Load image-mask pairs
    pairs = collect_image_mask_pairs(DATASET_DIR)
    train_pairs, val_pairs, test_pairs = split_by_patient(pairs)

    print("Testing pairs:", len(test_pairs))

    # Keep only test slices that actually have tumor pixels for visualization
    tumor_test_pairs = []

    for image_path, mask_path in test_pairs:
        from PIL import Image
        mask = Image.open(mask_path).convert("L")
        mask_array = np.array(mask)

        if mask_array.max() > 0:
            tumor_test_pairs.append((image_path, mask_path))

    print("Tumor-containing test pairs:", len(tumor_test_pairs))

    test_dataset = BrainMRISegmentationDataset(
        tumor_test_pairs,
        image_size=(128, 128)
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=1,
        shuffle=False
    )

    # Load trained model
    model = UNet(in_channels=1, out_channels=1)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model = model.to(device)
    model.eval()

    dice_scores = []
    iou_scores = []

    print("Evaluating model...")

    with torch.no_grad():
        for idx, (image, true_mask) in enumerate(test_loader):
            image = image.to(device)
            true_mask = true_mask.to(device)

            raw_output = model(image)

            # Convert raw output to probability
            prob_mask = torch.sigmoid(raw_output)

            # Convert probability to binary mask
            pred_mask = (prob_mask > 0.5).float()

            dice = dice_score(pred_mask.cpu(), true_mask.cpu())
            iou = iou_score(pred_mask.cpu(), true_mask.cpu())

            dice_scores.append(dice)
            iou_scores.append(iou)

            # Save first 10 visual examples
            if idx < 10:
                image_np = image.cpu().squeeze().numpy()
                true_mask_np = true_mask.cpu().squeeze().numpy()
                pred_mask_np = pred_mask.cpu().squeeze().numpy()

                plt.figure(figsize=(12, 4))

                plt.subplot(1, 3, 1)
                plt.imshow(image_np, cmap="gray")
                plt.title("MRI Image")
                plt.axis("off")

                plt.subplot(1, 3, 2)
                plt.imshow(true_mask_np, cmap="gray")
                plt.title("True Mask")
                plt.axis("off")

                plt.subplot(1, 3, 3)
                plt.imshow(pred_mask_np, cmap="gray")
                plt.title(f"Predicted Mask\nDice: {dice:.3f}, IoU: {iou:.3f}")
                plt.axis("off")

                save_path = OUTPUT_DIR / f"prediction_{idx + 1}.png"
                plt.savefig(save_path, bbox_inches="tight")
                plt.close()

    avg_dice = sum(dice_scores) / len(dice_scores)
    avg_iou = sum(iou_scores) / len(iou_scores)

    print("Average Dice on tumor-containing test slices:", round(avg_dice, 4))
    print("Average IoU on tumor-containing test slices:", round(avg_iou, 4))
    print("Saved prediction images to:", OUTPUT_DIR)
    print("Evaluation complete.")


if __name__ == "__main__":
    main()