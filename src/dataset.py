import os
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


class GestureDataset(Dataset):
    """Dataset for gesture folders.

    Supported layouts:
    - <data_dir>/<subject>/<class_folder>/*.png
    - <data_dir>/<class_folder>/*.png
    """

    def __init__(self, data_dir, transform=None):
        self.data_dir = data_dir
        self.samples = []
        self.class_to_idx = {}
        self.default_transform = transform or transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])

        classes = set()
        for root, _, files in os.walk(self.data_dir):
            if any(f.lower().endswith((".png", ".jpg", ".jpeg")) for f in files):
                classes.add(os.path.basename(root))

        classes = sorted(classes)
        self.class_to_idx = {name: idx for idx, name in enumerate(classes)}

        for root, _, files in os.walk(self.data_dir):
            images = [f for f in files if f.lower().endswith((".png", ".jpg", ".jpeg"))]
            if not images:
                continue
            class_name = os.path.basename(root)
            if class_name not in self.class_to_idx:
                continue
            label = self.class_to_idx[class_name]
            for image_name in images:
                self.samples.append((os.path.join(root, image_name), label))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx, transform=None):
        path, label = self.samples[idx]
        image = Image.open(path).convert("RGB")
        t = transform or self.default_transform
        image = t(image)
        return image, label
