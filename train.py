# ===================================
# MULTI-TASK TRAINING – AGE + GENDER + ETHNICITY
# EfficientNet-B0, Mixed Precision, Class Weights
# ===================================
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
import pandas as pd
from PIL import Image
import numpy as np
from tqdm import tqdm
import timm
import os
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Load data
df = pd.read_csv("utkface_labels.csv")
train_df, val_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df['race'])

# Transforms (Albumentations style but with torchvision)
transform_train = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.3, contrast=0.3),
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

transform_val = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])


# Dataset
class UTKDataset(Dataset):
    def __init__(self, dataframe, transform=None):
        self.df = dataframe
        self.transform = transform

    def __len__(self): return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = Image.open(row['path']).convert('RGB')
        age = torch.tensor(row['age'], dtype=torch.float32)
        gender = torch.tensor(row['gender'], dtype=torch.long)
        race = torch.tensor(row['race'], dtype=torch.long)

        if self.transform:
            img = self.transform(img)

        return img, age, gender, race


train_ds = UTKDataset(train_df, transform_train)
val_ds = UTKDataset(val_df, transform_val)

train_loader = DataLoader(train_ds, batch_size=64, shuffle=True, num_workers=4, pin_memory=True)
val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=4, pin_memory=True)

# Class weights for ethnicity (to fix imbalance)
race_weights = compute_class_weight('balanced', classes=np.unique(df['race']), y=df['race'])
race_weights = torch.tensor(race_weights, dtype=torch.float32).to(device)


# Model: EfficientNet-B0 with 3 heads
class MultiTaskModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = timm.create_model('efficientnet_b0', pretrained=True, num_classes=0)
        feat = self.backbone.num_features

        # Heads
        self.age_head = nn.Sequential(nn.Linear(feat, 1))
        self.gender_head = nn.Sequential(nn.Linear(feat, 2))
        self.race_head = nn.Sequential(nn.Linear(feat, 5))

    def forward(self, x):
        x = self.backbone(x)
        age = self.age_head(x).squeeze(-1)
        gender = self.gender_head(x)
        race = self.race_head(x)
        return age, gender, race


model = MultiTaskModel().to(device)
model = torch.nn.DataParallel(model)  # for speed

# Losses
criterion_age = nn.L1Loss()
criterion_gender = nn.CrossEntropyLoss()
criterion_race = nn.CrossEntropyLoss(weight=race_weights)

optimizer = optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=20)


# Training loop
def train_epoch():
    model.train()
    total_loss = 0
    for img, age, gender, race in tqdm(train_loader, desc="Training"):
        img, age, gender, race = img.to(device), age.to(device), gender.to(device), race.to(device)

        optimizer.zero_grad()
        pred_age, pred_gender, pred_race = model(img)

        loss_age = criterion_age(pred_age, age)
        loss_gender = criterion_gender(pred_gender, gender)
        loss_race = criterion_race(pred_race, race)

        loss = loss_age + loss_gender + loss_race * 1.5  # race a bit more weight
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
    return total_loss / len(train_loader)


@torch.no_grad()
def val_epoch():
    model.eval()
    mae = 0
    gender_correct = 0
    race_correct = 0
    total = 0

    for img, age, gender, race in tqdm(val_loader, desc="Validating"):
        img = img.to(device)
        pred_age, pred_gender, pred_race = model(img)

        mae += (pred_age.cpu() - age).abs().mean().item()
        gender_correct += (pred_gender.argmax(1).cpu() == gender).sum().item()
        race_correct += (pred_race.argmax(1).cpu() == race).sum().item()
        total += len(img)

    return {
        "MAE": mae / len(val_loader),
        "Gender Acc": gender_correct / total,
        "Race Acc": race_correct / total
    }


# TRAIN (10 epochs fast on laptop)
print("STARTING TRAINING...")
for epoch in range(1, 11):
    train_loss = train_epoch()
    val_metrics = val_epoch()
    scheduler.step()
    print(
        f"Epoch {epoch} | Loss: {train_loss:.4f} | Val MAE: {val_metrics['MAE']:.2f} | Gender: {val_metrics['Gender Acc']:.1%} | Race: {val_metrics['Race Acc']:.1%}")

# Save final model
torch.save(model.state_dict(), "best_multitask_model.pth")
print("MODEL SAVED → best_multitask_model.pth")