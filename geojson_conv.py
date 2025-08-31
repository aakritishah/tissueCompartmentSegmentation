import os
import json
import shutil
from PIL import Image, ImageDraw

# --- CONFIG ---
geojson_folder = "geojsons"        # folder with .geojson files
png_folder = "patches"             # folder with original .png files
output_folder = "output_masks"     # parent folder for subfolders
image_size = (2000, 2000)          # change if patch size is different

os.makedirs(output_folder, exist_ok=True)

# --- PROCESS ---
for geojson_file in os.listdir(geojson_folder):
    if not geojson_file.endswith(".geojson"):
        continue

    geojson_path = os.path.join(geojson_folder, geojson_file)
    base_name = os.path.splitext(geojson_file)[0]   # patch20x_10000_10000_325_png
    patch_id = base_name.replace("_png", "")        # patch20x_10000_10000_325
    png_name = patch_id + ".png"
    mask_name = patch_id + "_mask.png"

    # --- Create patch-specific folder ---
    patch_folder = os.path.join(output_folder, patch_id)
    os.makedirs(patch_folder, exist_ok=True)

    # --- Load GeoJSON ---
    with open(geojson_path, "r") as f:
        data = json.load(f)

    # Sometimes it's a dict, sometimes a list
    features = data["features"] if isinstance(data, dict) and "features" in data else data

    # --- Create blank mask (white) ---
    mask = Image.new("L", image_size, 255)
    draw = ImageDraw.Draw(mask)

    # --- Draw polygons ---
    for feature in features:
        geom = feature.get("geometry", {})
        if geom.get("type") == "Polygon":
            coords = [(x, y) for x, y in geom["coordinates"][0]]
            draw.polygon(coords, fill=0)
        elif geom.get("type") == "MultiPolygon":
            for poly in geom["coordinates"]:
                coords = [(x, y) for x, y in poly[0]]
                draw.polygon(coords, fill=0)

    # --- Save mask ---
    mask.save(os.path.join(patch_folder, mask_name))

    # --- Copy original PNG ---
    src_png_path = os.path.join(png_folder, png_name)
    dst_png_path = os.path.join(patch_folder, png_name)
    if os.path.exists(src_png_path):
        shutil.copy(src_png_path, dst_png_path)
    else:
        print(f"⚠️ Warning: PNG not found for {geojson_file}")
