import json
import os


def save_label_map(label_map, out_path):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf8") as f:
        json.dump(label_map, f, ensure_ascii=False, indent=2)


def load_label_map(path):
    with open(path, "r", encoding="utf8") as f:
        return json.load(f)
