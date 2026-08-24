import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split, TensorDataset
from sklearn.metrics import confusion_matrix, classification_report
from PIL import Image
import numpy as np
import os

print("=== PART 2: Image Classifier ===")
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 1. Load Fashion-MNIST
transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
])

# Create data folder if missing
os.makedirs("./data", exist_ok=True)

train_full = datasets.FashionMNIST(root='./data', train=True, download=True, transform=transform)
test_set = datasets.FashionMNIST(root='./data', train=False, download=True, transform=transform)
train_size, val_size = 55000, 5000
train_set, val_set = random_split(train_full, [train_size, val_size])
print(f"Train: {len(train_set)}, Val: {len(val_set)}, Test: {len(test_set)}")

# 2. Backbone (ResNet-18) and feature caching
from torchvision import models
backbone = models.resnet18(weights='DEFAULT')
backbone.fc = nn.Identity()
backbone = backbone.to(device).eval()

def extract_features(loader):
    feats, labs = [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            feats.append(backbone(x).cpu())
            labs.append(y)
    return torch.cat(feats), torch.cat(labs)

batch_size = 256
train_loader = DataLoader(train_set, batch_size, shuffle=False)
val_loader = DataLoader(val_set, batch_size)
test_loader = DataLoader(test_set, batch_size)

print("Extracting features from frozen backbone...")
train_feats, train_labs = extract_features(train_loader)
val_feats, val_labs = extract_features(val_loader)
test_feats, test_labs = extract_features(test_loader)

# 3. Small classifier head
class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(512, 256)
        self.fc2 = nn.Linear(256, 10)
        self.relu = nn.ReLU()
    def forward(self, x):
        return self.fc2(self.relu(self.fc1(x)))

head = Head().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(head.parameters(), lr=1e-3)

train_ds = TensorDataset(train_feats, train_labs)
val_ds = TensorDataset(val_feats, val_labs)
train_ld = DataLoader(train_ds, 128, shuffle=True)
val_ld = DataLoader(val_ds, 128)

print("Training head (feature extraction)...")
for epoch in range(15):
    head.train()
    for xb, yb in train_ld:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad()
        loss = criterion(head(xb), yb)
        loss.backward()
        optimizer.step()
    
    head.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for xb, yb in val_ld:
            xb, yb = xb.to(device), yb.to(device)
            preds = head(xb).argmax(1)
            correct += (preds == yb).sum().item()
            total += yb.size(0)
    val_acc = correct / total
    if (epoch+1) % 5 == 0:
        print(f"Epoch {epoch+1}, Val Acc: {val_acc:.4f}")

# 4. Final Test Evaluation
test_ld = DataLoader(TensorDataset(test_feats, test_labs), 128)
preds, truths = [], []
head.eval()
with torch.no_grad():
    for xb, yb in test_ld:
        xb = xb.to(device)
        preds.extend(head(xb).argmax(1).cpu().numpy())
        truths.extend(yb.numpy())

test_acc = np.mean(np.array(preds) == np.array(truths))
print(f"\n✅ Test Accuracy: {test_acc:.4f}")

classes = ['T-shirt', 'Trouser', 'Pullover', 'Dress', 'Coat', 
           'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']
cm = confusion_matrix(truths, preds)
print("\nConfusion Matrix:\n", cm)
print("\nClassification Report:")
print(classification_report(truths, preds, target_names=classes))

# 5. Save model
os.makedirs("models", exist_ok=True)
torch.save({
    'backbone': backbone.state_dict(),
    'head': head.state_dict(),
    'classes': classes
}, "models/product_classifier.pt")
print("✅ Saved models/product_classifier.pt")

# 6. Export 5 sample images as actual PNG files
raw = datasets.FashionMNIST(root='./data', train=False, download=True)
os.makedirs("data/sample_images", exist_ok=True)
for i, idx in enumerate([0, 10, 20, 30, 40]):
    img, label = raw[idx]
    img.save(f"data/sample_images/{label:02d}_{classes[label]}.png")
print("✅ Exported 5 sample images to data/sample_images/")

print("\n🎯 Part 2 complete!")