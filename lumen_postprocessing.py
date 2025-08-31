import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Paths
root_dir = r"C:\\Users\\aakriti\\Downloads\\predictions\\nnunet_images"
save_dir = os.path.join(root_dir, "postprocessed_240_flood")
os.makedirs(save_dir, exist_ok=True)

# Threshold for lumen detection (white pixels in original image)
LUMEN_THRESHOLD = 240  # adjust if needed (0-255)

# Morphology kernels
small_kernel = np.ones((3, 3), np.uint8)
large_kernel = np.ones((5, 5), np.uint8)

def dice_score(mask1, mask2):
    """Compute Dice coefficient for binary masks."""
    mask1 = (mask1 > 0).astype(np.uint8)
    mask2 = (mask2 > 0).astype(np.uint8)
    intersection = np.sum(mask1 * mask2)
    size1 = np.sum(mask1)
    size2 = np.sum(mask2)
    if size1 + size2 == 0:
        return 1.0
    return (2.0 * intersection) / (size1 + size2)

def remove_small_objects(mask, min_size=200):
    """Remove connected components smaller than min_size pixels."""
    nb_components, output, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    sizes = stats[1:, -1]
    nb_components -= 1

    cleaned_mask = np.zeros_like(mask)
    for i in range(nb_components):
        if sizes[i] >= min_size:
            cleaned_mask[output == i + 1] = 255
    return cleaned_mask

for folder in os.listdir(root_dir):
    folder_path = os.path.join(root_dir, folder)
    if not os.path.isdir(folder_path):
        continue

    original_img_path = None
    prediction_path = None
    epi_mask_path = None  # ground truth

    for file in os.listdir(folder_path):
        file_lower = file.lower()

        if file_lower.endswith(".png"):
            if "nii.gz" in file_lower:  # nnU-Net prediction
                prediction_path = os.path.join(folder_path, file)
            elif "epithelium_mask" in file_lower:  # GT mask
                epi_mask_path = os.path.join(folder_path, file)
            else:  # This must be the original tissue image
                original_img_path = os.path.join(folder_path, file)

    if not original_img_path or not prediction_path or not epi_mask_path:
        print(f"Skipping {folder}: missing required files")
        continue

    # --- Load images ---
    orig_img = cv2.imread(original_img_path, cv2.IMREAD_GRAYSCALE)
    pred_mask = cv2.imread(prediction_path, cv2.IMREAD_GRAYSCALE)
    gt_mask = cv2.imread(epi_mask_path, cv2.IMREAD_GRAYSCALE)

    # Ensure same size
    if pred_mask.shape != orig_img.shape:
        orig_img = cv2.resize(orig_img, (pred_mask.shape[1], pred_mask.shape[0]))
    if gt_mask.shape != pred_mask.shape:
        gt_mask = cv2.resize(gt_mask, (pred_mask.shape[1], pred_mask.shape[0]))

    # --- Lumen detection from original image ---
    lumen_mask = (orig_img >= LUMEN_THRESHOLD).astype(np.uint8) * 255

    # --- Add lumen to prediction ---
    combined_mask = np.clip(pred_mask + lumen_mask, 0, 255).astype(np.uint8)

    # --- Morphological cleanup ---
    # Step 1: Remove very small specks
    combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_OPEN, small_kernel, iterations=2)
    combined_mask = remove_small_objects(combined_mask, min_size=200)  # remove tiny noise

    # Step 2: Fill small gaps inside epithelium
    combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, large_kernel, iterations=3)

    # Step 3: Dilate slightly to ensure lumen fully filled
    combined_mask = cv2.dilate(combined_mask, large_kernel, iterations=1)

    
    # --- Dice score calculation ---
    dice = dice_score(combined_mask, gt_mask)
    print(f"{folder} → Dice after postprocessing: {dice:.4f}")

    # --- Save side-by-side visual ---
    fig, axs = plt.subplots(1, 2, figsize=(8, 4))
    axs[0].imshow(gt_mask, cmap="gray")
    axs[0].set_title("Ground Truth")
    axs[0].axis("off")

    axs[1].imshow(combined_mask, cmap="gray")
    axs[1].set_title(f"Postprocessed\nDice: {dice:.4f}")
    axs[1].axis("off")

    plt.tight_layout()
    save_path = os.path.join(save_dir, f"{folder}_comparison.png")
    plt.savefig(save_path, dpi=150)
    plt.close()

print("Postprocessing complete. Visuals saved.")
