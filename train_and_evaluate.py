import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc
from sklearn.preprocessing import label_binarize
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import kagglehub

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

os.makedirs("outputs", exist_ok=True)

downloaded_path = kagglehub.dataset_download("lyensoetanto/vehicle-images-dataset")


def find_dataset_root(base_dir):
    for root, dirs, _ in os.walk(base_dir):
        if "Sedan" in dirs and "Truck" in dirs:
            return root
    raise FileNotFoundError("dataset folders not found")


DATA_DIR = find_dataset_root(downloaded_path)
CLASS_NAMES = sorted([d for d in os.listdir(DATA_DIR) if os.path.isdir(os.path.join(DATA_DIR, d))])
NUM_CLASSES = len(CLASS_NAMES)
print("classes:", CLASS_NAMES)

MAX_PER_CLASS = 350
all_paths, all_labels = [], []

for idx, cls_name in enumerate(CLASS_NAMES):
    cls_folder = os.path.join(DATA_DIR, cls_name)
    imgs = [os.path.join(cls_folder, f) for f in os.listdir(cls_folder)
            if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    random.shuffle(imgs)
    selected = imgs[:MAX_PER_CLASS]
    all_paths.extend(selected)
    all_labels.extend([idx] * len(selected))

print("total images:", len(all_paths))

indices = np.arange(len(all_paths))
train_idx, val_idx = train_test_split(
    indices, test_size=0.20, stratify=all_labels, random_state=SEED
)

train_transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

val_transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])


class VehicleDataset(Dataset):
    def __init__(self, paths, labels, transform=None):
        self.paths = paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, self.labels[idx]


train_dataset = VehicleDataset([all_paths[i] for i in train_idx], [all_labels[i] for i in train_idx], train_transform)
val_dataset = VehicleDataset([all_paths[i] for i in val_idx], [all_labels[i] for i in val_idx], val_transform)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=0)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=0)

train_labels_arr = np.array([all_labels[i] for i in train_idx])
class_counts = np.bincount(train_labels_arr)
class_weights = 1.0 / (class_counts + 1e-6)
class_weights = class_weights / class_weights.sum() * NUM_CLASSES
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
weights_tensor = torch.FloatTensor(class_weights).to(device)


def build_model(num_classes):
    try:
        model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    except Exception:
        model = models.resnet18(weights=None)
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(in_features, num_classes)
    )
    return model


model = build_model(NUM_CLASSES).to(device)
criterion = nn.CrossEntropyLoss(weight=weights_tensor)
optimizer = optim.Adam(model.parameters(), lr=0.0005, weight_decay=1e-4)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=2)

EPOCHS = 8
train_losses, val_losses = [], []
best_val_loss = float('inf')

for epoch in range(1, EPOCHS + 1):
    model.train()
    running_train_loss = 0.0
    for imgs, labels in train_loader:
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_train_loss += loss.item() * imgs.size(0)

    epoch_train_loss = running_train_loss / len(train_dataset)
    train_losses.append(epoch_train_loss)

    model.eval()
    running_val_loss = 0.0
    correct = 0
    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            running_val_loss += loss.item() * imgs.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()

    epoch_val_loss = running_val_loss / len(val_dataset)
    val_acc = correct / len(val_dataset) * 100
    val_losses.append(epoch_val_loss)
    scheduler.step(epoch_val_loss)

    print(f"epoch {epoch}/{EPOCHS} | train loss: {epoch_train_loss:.4f} | val loss: {epoch_val_loss:.4f} | acc: {val_acc:.2f}%")

    if epoch_val_loss < best_val_loss:
        best_val_loss = epoch_val_loss
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'train_losses': train_losses,
            'val_losses': val_losses,
            'class_names': CLASS_NAMES
        }, 'vehicle_model.pth')

checkpoint = torch.load('vehicle_model.pth', map_location=device, weights_only=False)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

y_true, y_pred, y_probs = [], [], []
with torch.no_grad():
    for imgs, labels in val_loader:
        imgs = imgs.to(device)
        outputs = model(imgs)
        probs = torch.softmax(outputs, dim=1)
        y_probs.extend(probs.cpu().numpy())
        y_pred.extend(outputs.argmax(dim=1).cpu().numpy())
        y_true.extend(labels.numpy())

y_true = np.array(y_true)
y_pred = np.array(y_pred)
y_probs = np.array(y_probs)

threshold = 0.50
max_probs = y_probs.max(axis=1)
accepted_mask = max_probs >= threshold
if accepted_mask.sum() > 0:
    thresh_acc = (y_pred[accepted_mask] == y_true[accepted_mask]).mean() * 100
    print(f"acc at threshold {threshold}: {thresh_acc:.2f}% ({accepted_mask.sum()}/{len(y_true)})")

plt.figure(figsize=(8, 5))
plt.plot(range(1, EPOCHS + 1), train_losses, marker='o', label='train loss')
plt.plot(range(1, EPOCHS + 1), val_losses, marker='s', label='val loss')
plt.title('training vs validation loss')
plt.xlabel('epoch')
plt.ylabel('loss')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig('outputs/loss_curve.png', dpi=150)
plt.close()

cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(9, 7))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
plt.title('confusion matrix')
plt.xlabel('predicted')
plt.ylabel('actual')
plt.xticks(rotation=30, ha='right')
plt.tight_layout()
plt.savefig('outputs/confusion_matrix.png', dpi=150)
plt.close()

print(classification_report(y_true, y_pred, target_names=CLASS_NAMES))

for i, cls in enumerate(CLASS_NAMES):
    tp = cm[i, i]
    fp = cm[:, i].sum() - tp
    fn = cm[i, :].sum() - tp
    tn = cm.sum() - (tp + fp + fn)
    tpr = tp / (tp + fn + 1e-6)
    fpr = fp / (fp + tn + 1e-6)
    print(f"{cls:22s} | tp={tp:3d} tn={tn:4d} fp={fp:3d} fn={fn:3d} | tpr={tpr:.3f} fpr={fpr:.3f}")

y_true_bin = label_binarize(y_true, classes=list(range(NUM_CLASSES)))
plt.figure(figsize=(8, 6))
for i in range(NUM_CLASSES):
    fpr_c, tpr_c, _ = roc_curve(y_true_bin[:, i], y_probs[:, i])
    roc_auc = auc(fpr_c, tpr_c)
    plt.plot(fpr_c, tpr_c, label=f'{CLASS_NAMES[i]} (auc={roc_auc:.2f})')
plt.plot([0, 1], [0, 1], 'k--', label='random')
plt.title('roc curve')
plt.xlabel('false positive rate')
plt.ylabel('true positive rate')
plt.legend(loc='lower right', fontsize=8)
plt.grid(True)
plt.tight_layout()
plt.savefig('outputs/roc_curve.png', dpi=150)
plt.close()

filters = model.conv1.weight.data.cpu().clone()
filters = (filters - filters.min()) / (filters.max() - filters.min())
fig, axes = plt.subplots(4, 4, figsize=(6, 6))
for idx, ax in enumerate(axes.flat):
    ax.imshow(filters[idx].permute(1, 2, 0))
    ax.axis('off')
plt.suptitle('conv1 filters')
plt.tight_layout()
plt.savefig('outputs/conv1_filters.png', dpi=150)
plt.close()

sample_img, _ = val_dataset[0]
with torch.no_grad():
    fmap = model.conv1(sample_img.unsqueeze(0).to(device)).squeeze(0).cpu()
fig, axes = plt.subplots(4, 4, figsize=(6, 6))
for idx, ax in enumerate(axes.flat):
    ax.imshow(fmap[idx], cmap='viridis')
    ax.axis('off')
plt.suptitle('conv1 feature maps')
plt.tight_layout()
plt.savefig('outputs/feature_maps.png', dpi=150)
plt.close()

print("done")