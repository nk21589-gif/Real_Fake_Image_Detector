
import os
import time
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import TensorDataset, DataLoader


DATA_DIR = "data"
MODEL_PATH = "model.pth"
EPOCHS = 10
BATCH_SIZE = 256
LEARNING_RATE = 0.002
CLASSES = ["FAKE", "REAL"]


def load_folder(split):
    images, labels = [], []
    for label, cls in enumerate(CLASSES):
        folder = os.path.join(DATA_DIR, split, cls)
        for name in os.listdir(folder):
            img = Image.open(os.path.join(folder, name)).convert("RGB").resize((32, 32))
            images.append(np.array(img))
            labels.append(label)
    x = torch.tensor(np.array(images), dtype=torch.float32).permute(0, 3, 1, 2)  # HWC -> CHW
    x = (x / 255.0 - 0.5) / 0.5                                                    # normalize
    y = torch.tensor(labels, dtype=torch.float32)
    print(f"Loaded {split}: {len(y)} images")
    return x, y



class CNN(nn.Module):

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),     # 32 -> 16
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),    # 16 -> 8
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2), # 8 -> 4
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 128), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(128, 1),
        )

    def forward(self, x):
        return self.classifier(self.features(x)).squeeze(1)



def accuracy(model, loader, device):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            pred = (torch.sigmoid(model(x)) >= 0.5).float()
            correct += (pred == y).sum().item()
            total += len(y)
    return correct / total


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    x_train, y_train = load_folder("train")
    x_test, y_test = load_folder("test")
    train_loader = DataLoader(TensorDataset(x_train, y_train), batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(TensorDataset(x_test, y_test), batch_size=BATCH_SIZE)

    model = CNN().to(device)
    loss_fn = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    for epoch in range(1, EPOCHS + 1):
        start = time.time()
        model.train()
        total_loss = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            if torch.rand(1).item() < 0.5:
                x = torch.flip(x, dims=[3])
            loss = loss_fn(model(x), y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(y)

        test_acc = accuracy(model, test_loader, device)
        print(f"Epoch {epoch}/{EPOCHS} | loss {total_loss / len(y_train):.4f} | "
              f"test accuracy {test_acc:.4f} | {time.time() - start:.0f}s")

    torch.save(model.state_dict(), MODEL_PATH)


if __name__ == "__main__":
    main()
