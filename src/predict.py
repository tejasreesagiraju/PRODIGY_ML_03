import argparse
import json
import os

import cv2
import torch
from PIL import Image
from torchvision import transforms

from model import create_model


def load_checkpoint(path):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    checkpoint = torch.load(path, map_location=device)
    class_to_idx = checkpoint.get("class_to_idx")

    label_map_path = os.path.join(os.path.dirname(path), "label_map.json")
    if os.path.exists(label_map_path):
        with open(label_map_path, "r", encoding="utf8") as f:
            class_to_idx = json.load(f)

    if not class_to_idx:
        raise RuntimeError("No class map found in checkpoint or label_map.json")

    model = create_model(num_classes=len(class_to_idx), pretrained=False)
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    model.eval()

    idx_to_class = {int(v): k for k, v in class_to_idx.items()}
    return model, idx_to_class, device


def _build_transform():
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])


def predict_image(model, device, idx_to_class, image_path):
    transform = _build_transform()
    image = Image.open(image_path).convert("RGB")
    x = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        pred_idx = model(x).argmax(dim=1).item()
    return idx_to_class[int(pred_idx)]


def predict_video(model, device, idx_to_class, video_path):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        x = transform(frame).unsqueeze(0).to(device)
        with torch.no_grad():
            pred_idx = model(x).argmax(dim=1).item()
        label = idx_to_class[int(pred_idx)]

        cv2.putText(frame, label, (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
        cv2.imshow("Gesture Prediction", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--image")
    parser.add_argument("--video")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    model, idx_to_class, device = load_checkpoint(args.checkpoint)

    if args.image:
        prediction = predict_image(model, device, idx_to_class, args.image)
        print(f"Prediction: {prediction}")
    elif args.video:
        predict_video(model, device, idx_to_class, args.video)
    else:
        print("Provide either --image or --video")
