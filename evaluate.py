import csv
import os

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import (
    AutoImageProcessor,
    AutoModelForImageClassification,
    ViTForImageClassification,
    ViTImageProcessor,
)

IMAGE_FOLDER = "test_images"

# Same models and settings as the app
MODELS = {
    "ashish-001": {
        "id": "ashish-001/deepfake-detection-using-ViT",
        "real_ids": [1],
        "crop_face": True,
    },
    "NYUAD": {
        "id": "NYUAD-ComNets/NYUAD_AI-generated_images_detector",
        "real_ids": None,
        "crop_face": False,
    },
}
REAL_WORDS = ("real", "human", "authentic", "realism", "natural")


def load_model(model_id):
    try:
        processor = AutoImageProcessor.from_pretrained(model_id)
    except (ValueError, OSError):
        processor = ViTImageProcessor(
            size={"height": 224, "width": 224},
            image_mean=[0.5, 0.5, 0.5],
            image_std=[0.5, 0.5, 0.5],
        )
    try:
        model = AutoModelForImageClassification.from_pretrained(model_id)
    except (ValueError, OSError):
        model = ViTForImageClassification.from_pretrained(model_id)
    model.eval()
    return processor, model


def load_face_detector():
    try:
        path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        return cv2.CascadeClassifier(path)
    except Exception:
        return None


def crop_face(image, detector, margin=0.2):
    if detector is None:
        return None
    img = np.array(image)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    faces = detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
    if len(faces) == 0:
        return None
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
    mx, my = int(w * margin), int(h * margin)
    x1, y1 = max(x - mx, 0), max(y - my, 0)
    x2, y2 = min(x + w + mx, img.shape[1]), min(y + h + my, img.shape[0])
    return Image.fromarray(img[y1:y2, x1:x2])


def predict(image, processor, model, real_ids):
    inputs = processor(images=image, return_tensors="pt")
    with torch.no_grad():
        logits = model(**inputs).logits
    probs = torch.softmax(logits, dim=1)[0].tolist()

    if real_ids is None:
        real_ids = [i for i, name in model.config.id2label.items()
                    if any(w in str(name).lower() for w in REAL_WORDS)]

    real_prob = sum(probs[i] for i in real_ids)
    label = "Real" if real_prob >= 0.5 else "Fake"
    confidence = max(real_prob, 1 - real_prob)
    return label, confidence


def main():
    files = sorted(
        f for f in os.listdir(IMAGE_FOLDER)
        if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))
    )
    if not files:
        print("No images found in", IMAGE_FOLDER)
        return

    detector = load_face_detector()
    results = {f: {} for f in files}

    for short_name, cfg in MODELS.items():
        print(f"Loading {short_name}...")
        processor, model = load_model(cfg["id"])

        for f in files:
            image = Image.open(os.path.join(IMAGE_FOLDER, f)).convert("RGB")
            if cfg["crop_face"]:
                face = crop_face(image, detector)
                if face is not None:
                    image = face
            results[f][short_name] = predict(image, processor, model, cfg["real_ids"])

    # ---- Print the results table ----
    print("\n" + "=" * 70)
    print(f"{'Image':<18}{'Actual':<8}{'ashish-001':<20}{'NYUAD':<20}")
    print("-" * 70)

    correct = {name: 0 for name in MODELS}
    rows = []
    for f in files:
        actual = "Real" if f.lower().startswith("real") else "Fake"
        row = [f, actual]
        line = f"{f:<18}{actual:<8}"
        for name in MODELS:
            label, conf = results[f][name]
            ok = label == actual
            correct[name] += ok
            mark = "OK" if ok else "X "
            line += f"{mark} {label} {conf * 100:5.1f}%     "
            row += [label, f"{conf * 100:.1f}%", "Correct" if ok else "Wrong"]
        print(line)
        rows.append(row)

    print("-" * 70)
    for name in MODELS:
        acc = correct[name] / len(files) * 100
        print(f"{name} accuracy: {correct[name]}/{len(files)} = {acc:.1f}%")
    print("=" * 70)

    # ---- Save to CSV (opens in Excel) ----
    with open("results.csv", "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["Image", "Actual",
                         "ashish-001 prediction", "ashish-001 confidence", "ashish-001 result",
                         "NYUAD prediction", "NYUAD confidence", "NYUAD result"])
        writer.writerows(rows)
    print("Results saved to results.csv")


if __name__ == "__main__":
    main()