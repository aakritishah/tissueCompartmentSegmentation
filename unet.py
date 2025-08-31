import os
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np
import cv2

# --- Simple U-Net ---
class SimpleUNet(nn.Module):
    def __init__(self):
        super().__init__()

        def conv_block(in_c, out_c):
            return nn.Sequential(
                nn.Conv2d(in_c, out_c, 3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_c, out_c, 3, padding=1),
                nn.ReLU(inplace=True)
            )

        self.enc1 = conv_block(3, 32)
        self.enc2 = conv_block(32, 64)
        self.enc3 = conv_block(64, 128)

        self.pool = nn.MaxPool2d(2)
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)

        self.dec2 = conv_block(128 + 64, 64)
        self.dec1 = conv_block(64 + 32, 32)
        self.final = nn.Conv2d(32, 1, kernel_size=1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        d2 = self.dec2(torch.cat([self.up(e3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up(d2), e1], dim=1))
        return self.final(d1)


# --- Dice Loss ---
class DiceLoss(nn.Module):
    def __init__(self, smooth=1e-6):
        super().__init__()
        self.smooth = smooth

    def forward(self, inputs, targets):
        inputs = torch.sigmoid(inputs)
        inputs = inputs.view(-1)
        targets = targets.view(-1)
        intersection = (inputs * targets).sum()
        return 1 - (2 * intersection + self.smooth) / (inputs.sum() + targets.sum() + self.smooth)

# --- Dice Score ---
def dice_score(preds, targets, smooth=1e-6):
    preds = preds.view(-1)
    targets = targets.view(-1)
    intersection = (preds * targets).sum()
    return (2. * intersection + smooth) / (preds.sum() + targets.sum() + smooth)

# --- Simple Dataset ---
class SimpleDataset(Dataset):
    def __init__(self, samples, augment=False):
        self.samples = samples
        self.augment = augment
        self.base_transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor()
        ])
        self.flip = transforms.RandomHorizontalFlip(p=0.5)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, mask_path = self.samples[idx]
        img = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")

        if self.augment:
            seed = torch.seed()
            torch.manual_seed(seed)
            img = self.flip(img)
            torch.manual_seed(seed)
            mask = self.flip(mask)

        img = self.base_transform(img)
        mask = self.base_transform(mask)
        mask = (mask > 0.5).float()

        return img, mask

import os
import torch
from PIL import Image
import matplotlib.pyplot as plt
from torchvision import transforms

import os
import torch
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np
import cv2

def predict_on_IU_data(model, device, save_dir):
    iu_root = r"C:\Users\aakriti\Downloads\annotated_dataset3"
    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor()
    ])
    
    model.eval()
    with torch.no_grad():
        for label in ["cancer", "non-cancer"]:
            label_dir = os.path.join(iu_root, label)
            save_subdir = os.path.join(save_dir, "iu_predictions", label)
            os.makedirs(save_subdir, exist_ok=True)

            img_paths = []
            for folder in os.listdir(label_dir):
                folder_path = os.path.join(label_dir, folder)
                if not os.path.isdir(folder_path):
                    continue

                epithelium_mask_path = None
                gt_image_path = None
                for file in os.listdir(folder_path):
                    if file.endswith(".png"):
                        if "epithelium_mask" in file.lower():
                            epithelium_mask_path = os.path.join(folder_path, file)
                        else:
                            gt_image_path = os.path.join(folder_path, file)

                if epithelium_mask_path and gt_image_path:
                    img_paths.append((gt_image_path, epithelium_mask_path))

            print(f"[{label}] Found {len(img_paths)} image pairs")

            for i, (gt_path, epi_mask_path) in enumerate(img_paths[:9]):
                # Load and preprocess image
                img = Image.open(gt_path).convert("RGB")
                input_tensor = transform(img).unsqueeze(0).to(device)

                # Model prediction (raw + threshold)
                pred = model(input_tensor)
                pred = torch.sigmoid(pred)
                pred = (pred > 0.5).float()

                # Load ground truth mask
                gt_mask = Image.open(epi_mask_path).convert("L")
                gt_tensor = transform(gt_mask)
                gt_tensor = (gt_tensor > 0.5).float().to(device)

                # Dice computation
                dice = dice_score(pred[0], gt_tensor).item()
                print(f"[{label} - {i}] Dice Score: {dice:.4f} for {os.path.basename(gt_path)}")

                # Save prediction figure
                fig, axs = plt.subplots(1, 3, figsize=(12, 4))
                axs[0].imshow(img)
                axs[0].set_title("Original")
                axs[1].imshow(gt_tensor[0].cpu(), cmap="gray")
                axs[1].set_title("Ground Truth")
                axs[2].imshow(pred[0][0].cpu(), cmap="gray")
                axs[2].set_title(f"Prediction\nDice: {dice:.4f}")

                for ax in axs:
                    ax.axis('off')
                plt.tight_layout()
                fname = f"{label}_pred_{i}.png"
                plt.savefig(os.path.join(save_subdir, fname))
                plt.close()


# --- Train ---
def train_unet():
    root = r"C:\Users\aakriti\Downloads\epi3"
    mask_dir = os.path.join(root, "masks")
    save_dir = r"C:\Users\aakriti\Downloads\unet_new_colornorm_8_9__70_epochs_plain"
    os.makedirs(save_dir, exist_ok=True)

    samples = []
    for f in os.listdir(root):
        if f.endswith(".tif"):
            name = os.path.splitext(f)[0]
            img_path = os.path.join(root, f)
            mask_path = os.path.join(mask_dir, f"{name}_mask.png")
            if os.path.exists(mask_path):
                samples.append((img_path, mask_path))

    train_samples = samples[:36]
    val_samples = samples[36:42]

    train_ds = SimpleDataset(train_samples, augment=True)
    val_ds = SimpleDataset(val_samples)
    train_loader = DataLoader(train_ds, batch_size=4, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=4)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SimpleUNet().to(device)

    dice_loss = DiceLoss()
    bce_loss = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([5.0]).to(device))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    def combined_loss(preds, masks):
        return 0.5 * dice_loss(preds, masks) + 0.5 * bce_loss(preds, masks)

    train_losses, val_losses, val_accuracies = [], [], []

    for epoch in range(70):
        model.train()
        total_loss = 0
        for img, mask in train_loader:
            img, mask = img.to(device), mask.to(device)
            out = model(img)
            loss = combined_loss(out, mask)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        avg_loss = total_loss / len(train_loader)

        model.eval()
        val_loss = 0
        correct, total = 0, 0
        total_dice = 0
        with torch.no_grad():
            for img, mask in val_loader:
                img, mask = img.to(device), mask.to(device)
                out = model(img)
                val_loss += combined_loss(out, mask).item()
                preds = (torch.sigmoid(out) > 0.5).float()
                correct += (preds == mask).sum().item()
                total += torch.numel(preds)
                total_dice += dice_score(preds, mask).item()
        val_acc = correct / total
        val_dice = total_dice / len(val_loader)

        train_losses.append(avg_loss)
        val_losses.append(val_loss / len(val_loader))
        val_accuracies.append(val_acc)

        print(f"Epoch {epoch+1} | Train Loss: {avg_loss:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f} | Dice: {val_dice:.4f}")

    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label="Train Loss")
    plt.plot(val_losses, label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.title("Loss Curve")

    plt.subplot(1, 2, 2)
    plt.plot(val_accuracies, label="Val Accuracy", color='green')
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.title("Validation Accuracy")

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "training_curves.png"))
    plt.close()

    model.eval()
    with torch.no_grad():
        for imgs, masks in val_loader:
            imgs = imgs.to(device)
            masks = masks.to(device)  # <-- FIXED LINE
            out = model(imgs)
            preds = (torch.sigmoid(out) > 0.5).float()
            for i in range(len(imgs)):
                fig, axs = plt.subplots(1, 3, figsize=(12, 4))
                axs[0].imshow(imgs[i].permute(1, 2, 0).cpu())
                axs[0].set_title("Input")
                axs[1].imshow(masks[i][0].cpu(), cmap='gray')
                axs[1].set_title("Ground Truth")
                axs[2].imshow(preds[i][0].cpu(), cmap='gray')
                d = dice_score(preds[i], masks[i]).item()
                axs[2].set_title(f"Prediction\nDice: {d:.4f}")
                for ax in axs:
                    ax.axis('off')
                plt.tight_layout()
                plt.savefig(os.path.join(save_dir, f"val_pred_{i}.png"))
                plt.close(fig)
            break

    predict_on_IU_data(model, device, save_dir)


if __name__ == "__main__":
    train_unet()
