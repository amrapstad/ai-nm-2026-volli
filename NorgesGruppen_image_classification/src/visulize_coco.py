import json
import random
from pathlib import Path

from PIL import Image, ImageDraw

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "NM_NGD_coco_dataset" / "train"
IMAGES_DIR = DATA_DIR / "images"
ANNOTATIONS_FILE = DATA_DIR / "annotations.json"
OUTPUT_DIR = BASE_DIR / "outputs" / "visualizations"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_coco():
    print("BASE_DIR:", BASE_DIR)
    print("DATA_DIR:", DATA_DIR)
    print("IMAGES_DIR:", IMAGES_DIR)
    print("ANNOTATIONS_FILE:", ANNOTATIONS_FILE)

    if not DATA_DIR.exists():
        raise FileNotFoundError(f"Fant ikke data-mappen: {DATA_DIR}")

    print("Files in train dir:", [p.name for p in DATA_DIR.iterdir()])

    if not ANNOTATIONS_FILE.exists():
        raise FileNotFoundError(f"Fant ikke annotations.json: {ANNOTATIONS_FILE}")

    with open(ANNOTATIONS_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    coco = load_coco()

    images = coco["images"]
    annotations = coco["annotations"]
    categories = {c["id"]: c["name"] for c in coco["categories"]}

    anns_by_image = {}
    for ann in annotations:
        anns_by_image.setdefault(ann["image_id"], []).append(ann)

    sample_images = random.sample(images, min(10, len(images)))

    for img_info in sample_images:
        image_id = img_info["id"]
        file_name = img_info["file_name"]
        image_path = IMAGES_DIR / file_name

        if not image_path.exists():
            print(f"Mangler bilde: {image_path}")
            continue

        image = Image.open(image_path).convert("RGB")
        draw = ImageDraw.Draw(image)

        for ann in anns_by_image.get(image_id, []):
            x, y, w, h = ann["bbox"]
            category_id = ann["category_id"]
            label = categories.get(category_id, str(category_id))

            draw.rectangle([x, y, x + w, y + h], outline="green", width=3)
            draw.text((x, max(0, y - 12)), label[:25], fill="green")

        output_path = OUTPUT_DIR / file_name
        image.save(output_path)
        print(f"Lagret: {output_path}")


if __name__ == "__main__":
    main()