from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import (
    DATASET_DIR,
    collect_image_mask_pairs,
    split_by_patient,
    BrainMRISegmentationDataset
)

from model import UNet


PROJECT_DIR = Path(__file__).parent
SAVED_MODELS_DIR = PROJECT_DIR / "saved_models"
SAVED_MODELS_DIR.mkdir(exist_ok=True)

MODEL_SAVE_PATH = SAVED_MODELS_DIR / "unet_brain_mri.pth"


# -----------------------------
# Metric functions
# -----------------------------

def dice_score(preds, targets, threshold=0.5, smooth=1e-6):
    """
    Dice Score measures overlap between predicted mask and true mask.
    1.0 = perfect overlap
    0.0 = no overlap
    """

    preds = torch.sigmoid(preds)
    preds = (preds > threshold).float()

    preds = preds.view(preds.size(0), -1)
    targets = targets.view(targets.size(0), -1)

    intersection = (preds * targets).sum(dim=1)
    total = preds.sum(dim=1) + targets.sum(dim=1)

    dice = (2.0 * intersection + smooth) / (total + smooth)

    return dice.mean().item()


def iou_score(preds, targets, threshold=0.5, smooth=1e-6):
    """
    IoU = Intersection over Union.
    Also measures overlap between predicted and true mask.
    """

    preds = torch.sigmoid(preds)
    preds = (preds > threshold).float()

    preds = preds.view(preds.size(0), -1)
    targets = targets.view(targets.size(0), -1)

    intersection = (preds * targets).sum(dim=1)
    union = preds.sum(dim=1) + targets.sum(dim=1) - intersection

    iou = (intersection + smooth) / (union + smooth)

    return iou.mean().item()


def dice_loss(preds, targets, smooth=1e-6):
    """
    Dice Loss helps the model learn segmentation overlap.
    Lower is better.
    """

    preds = torch.sigmoid(preds)

    preds = preds.view(preds.size(0), -1)
    targets = targets.view(targets.size(0), -1)

    intersection = (preds * targets).sum(dim=1)
    total = preds.sum(dim=1) + targets.sum(dim=1)

    dice = (2.0 * intersection + smooth) / (total + smooth)

    return 1.0 - dice.mean()


# -----------------------------
# Training setup
# -----------------------------

def train_one_epoch(model, dataloader, optimizer, bce_loss, device):
    model.train()

    total_loss = 0.0
    total_dice = 0.0
    total_iou = 0.0

    progress_bar = tqdm(dataloader, desc="Training", leave=False)

    for images, masks in progress_bar:
        images = images.to(device)
        masks = masks.to(device)

        optimizer.zero_grad()

        outputs = model(images)

        loss_bce = bce_loss(outputs, masks)
        loss_dice = dice_loss(outputs, masks)

        loss = loss_bce + loss_dice

        loss.backward()
        optimizer.step()

        batch_dice = dice_score(outputs, masks)
        batch_iou = iou_score(outputs, masks)

        total_loss += loss.item()
        total_dice += batch_dice
        total_iou += batch_iou

        progress_bar.set_postfix({
            "loss": loss.item(),
            "dice": batch_dice,
            "iou": batch_iou
        })

    avg_loss = total_loss / len(dataloader)
    avg_dice = total_dice / len(dataloader)
    avg_iou = total_iou / len(dataloader)

    return avg_loss, avg_dice, avg_iou


def validate_one_epoch(model, dataloader, bce_loss, device):
    model.eval()

    total_loss = 0.0
    total_dice = 0.0
    total_iou = 0.0

    with torch.no_grad():
        progress_bar = tqdm(dataloader, desc="Validation", leave=False)

        for images, masks in progress_bar:
            images = images.to(device)
            masks = masks.to(device)

            outputs = model(images)

            loss_bce = bce_loss(outputs, masks)
            loss_dice = dice_loss(outputs, masks)

            loss = loss_bce + loss_dice

            batch_dice = dice_score(outputs, masks)
            batch_iou = iou_score(outputs, masks)

            total_loss += loss.item()
            total_dice += batch_dice
            total_iou += batch_iou

    avg_loss = total_loss / len(dataloader)
    avg_dice = total_dice / len(dataloader)
    avg_iou = total_iou / len(dataloader)

    return avg_loss, avg_dice, avg_iou


def main():
    # Use GPU if available, otherwise CPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # Collect image-mask pairs
    pairs = collect_image_mask_pairs(DATASET_DIR)
    print("Total image-mask pairs:", len(pairs))

    train_pairs, val_pairs, test_pairs = split_by_patient(pairs)

    print("Training pairs:", len(train_pairs))
    print("Validation pairs:", len(val_pairs))
    print("Testing pairs:", len(test_pairs))

    # Create datasets
    train_dataset = BrainMRISegmentationDataset(
        train_pairs,
        image_size=(128, 128)
    )

    val_dataset = BrainMRISegmentationDataset(
        val_pairs,
        image_size=(128, 128)
    )

    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=8,
        shuffle=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=8,
        shuffle=False
    )

    # Create model
    model = UNet(in_channels=1, out_channels=1)
    model = model.to(device)

    # Loss function and optimizer
    bce_loss = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    # Start small since you are training on CPU
    num_epochs = 1

    best_val_loss = float("inf")

    print("Starting training...")

    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch + 1}/{num_epochs}")

        train_loss, train_dice, train_iou = train_one_epoch(
            model,
            train_loader,
            optimizer,
            bce_loss,
            device
        )

        val_loss, val_dice, val_iou = validate_one_epoch(
            model,
            val_loader,
            bce_loss,
            device
        )

        print(f"Train Loss: {train_loss:.4f}")
        print(f"Train Dice: {train_dice:.4f}")
        print(f"Train IoU:  {train_iou:.4f}")

        print(f"Val Loss:   {val_loss:.4f}")
        print(f"Val Dice:   {val_dice:.4f}")
        print(f"Val IoU:    {val_iou:.4f}")

        # Save the best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss

            torch.save(model.state_dict(), MODEL_SAVE_PATH)

            print("Saved best model to:", MODEL_SAVE_PATH)

    print("\nTraining complete.")


if __name__ == "__main__":
    main()