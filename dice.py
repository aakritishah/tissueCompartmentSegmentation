import numpy as np
from PIL import Image

def dice_score(img1_path, img2_path):
    # Load images in grayscale
    img1 = Image.open(img1_path).convert("L")
    img2 = Image.open(img2_path).convert("L")
    
    # Resize second mask to match the first
    img2 = img2.resize(img1.size, resample=Image.NEAREST)
    
    # Convert to binary masks (0/1)
    arr1 = np.array(img1) > 0
    arr2 = np.array(img2) > 0
    
    # Compute Dice coefficient
    intersection = np.logical_and(arr1, arr2).sum()
    total = arr1.sum() + arr2.sum()
    
    if total == 0:  # handle empty masks
        return 1.0 if arr1.sum() == arr2.sum() else 0.0
    
    dice = 2.0 * intersection / total
    return dice

if __name__ == "__main__":
    img1_path = "gt.png"
    img2_path = "morph.png"
    score = dice_score(img1_path, img2_path)
    print(f"Dice Score: {score:.4f}")
