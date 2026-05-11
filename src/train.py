import argparse
import os

import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset
from torchvision import transforms as T
from tqdm import tqdm

from dataset import GestureDataset
from model import create_model
from utils import save_label_map


def collate_fn(batch):
    imgs, labels = zip(*batch)
    return torch.stack(imgs), torch.tensor(labels, dtype=torch.long)


class SubsetWithTransform(Subset):
    def __init__(self, dataset, indices, transform=None):
        super().__init__(dataset, indices)
        self.transform = transform

    def __getitem__(self, idx):
        real_idx = self.indices[idx]
        return self.dataset.__getitem__(real_idx, transform=self.transform)

    def __getitems__(self, indices):
        return [self.__getitem__(idx) for idx in indices]


def train(data_dir, out_dir, epochs=10, batch_size=32, lr=1e-3, pretrained=True, freeze_backbone=False):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    dataset = GestureDataset(data_dir)
    if len(dataset) == 0:
        raise RuntimeError(f"No images found under: {data_dir}")

    os.makedirs(out_dir, exist_ok=True)
    class_to_idx = dataset.class_to_idx
    save_label_map(class_to_idx, os.path.join(out_dir, "label_map.json"))

    indices = list(range(len(dataset)))
    labels = [lbl for _, lbl in dataset.samples]
    train_idx, val_idx = train_test_split(indices, test_size=0.2, stratify=labels, random_state=42)

    train_transform = T.Compose([
        T.Resize((224, 224)),
        T.RandomHorizontalFlip(),
        T.RandomRotation(10),
        T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    val_transform = T.Compose([
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    train_ds = SubsetWithTransform(dataset, train_idx, transform=train_transform)
    val_ds = SubsetWithTransform(dataset, val_idx, transform=val_transform)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)

    model = create_model(
        num_classes=len(class_to_idx),
        pretrained=pretrained,
        freeze_backbone=freeze_backbone,
    ).to(device)

    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=lr)

    best_acc = 0.0
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for images, targets in tqdm(train_loader, desc=f"Train {epoch}/{epochs}"):
            images = images.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * images.size(0)

        train_loss /= len(train_loader.dataset)

        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for images, targets in tqdm(val_loader, desc="Validation"):
                images = images.to(device)
                targets = targets.to(device)
                outputs = model(images)
                preds = outputs.argmax(dim=1)
                correct += (preds == targets).sum().item()
                total += targets.size(0)

        val_acc = correct / total if total > 0 else 0.0
        print(f"Epoch {epoch}: train_loss={train_loss:.4f} val_acc={val_acc:.4f}")

        checkpoint = {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "class_to_idx": class_to_idx,
        }
        torch.save(checkpoint, os.path.join(out_dir, f"epoch_{epoch}.pth"))

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(checkpoint, os.path.join(out_dir, "best.pth"))


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--out_dir", default="checkpoints")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--freeze-backbone", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        pretrained=not args.no_pretrained,
        freeze_backbone=args.freeze_backbone,
    )
