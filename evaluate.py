# ================================================
# FINAL evaluate.py – 100% PAPER-READY (Nov 19, 2025)
# Generates Figure 8, 9, 10 + all metrics
# ================================================
import torch
import torch.nn as nn
import timm
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, accuracy_score, f1_score, roc_auc_score, classification_report, confusion_matrix
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import os

# ================== MODEL & DATASET CLASS ==================
class MultiTaskModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = timm.create_model('efficientnet_b0', pretrained=False, num_classes=0)
        feat = self.backbone.num_features
        self.age_head = nn.Sequential(nn.Linear(feat, 1))
        self.gender_head = nn.Sequential(nn.Linear(feat, 2))
        self.race_head = nn.Sequential(nn.Linear(feat, 5))

    def forward(self, x):
        f = self.backbone(x)
        return self.age_head(f).squeeze(-1), self.gender_head(f), self.race_head(f)

class UTKDataset(Dataset):
    def __init__(self, dataframe, transform=None):
        self.df = dataframe.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = Image.open(row['path']).convert('RGB')
        age = torch.tensor(row['age'], dtype=torch.float32)
        gender = torch.tensor(row['gender'], dtype=torch.long)
        race = torch.tensor(row['race'], dtype=torch.long)

        if self.transform:
            img = self.transform(img)

        return img, age, gender, race

# ================== LOAD MODEL & DATA ==================
device = torch.device("cpu")
print("Loading model...")
model = MultiTaskModel().to(device)
state_dict = torch.load("best_multitask_model.pth", map_location=device)
state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
model.load_state_dict(state_dict)
model.eval()

df = pd.read_csv("utkface_labels.csv")
df['gender_str'] = df['gender'].map({0: 'Male', 1: 'Female'})
df['race_str'] = df['race'].map({0: 'White', 1: 'Black', 2: 'Asian', 3: 'Indian', 4: 'Others'})

_, val_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df['race'])

transform_val = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

val_dataset = UTKDataset(val_df, transform_val)
val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False, num_workers=4, pin_memory=True)

# ================== EVALUATION ==================
print("Running evaluation...")
all_age_true, all_age_pred = [], []
all_gender_true, all_gender_pred, all_gender_prob = [], [], []
all_race_true, all_race_pred = [], []

with torch.no_grad():
    for img, age, gender, race in tqdm(val_loader, desc="Evaluating"):
        img = img.to(device)
        age_pred, gender_out, race_out = model(img)

        all_age_true.extend(age.tolist())
        all_age_pred.extend(age_pred.cpu().tolist())

        gender_pred = gender_out.argmax(1).cpu()
        all_gender_true.extend(gender.tolist())
        all_gender_pred.extend(gender_pred.tolist())
        all_gender_prob.extend(torch.softmax(gender_out, dim=1)[:, 1].cpu().tolist())

        race_pred = race_out.argmax(1).cpu()
        all_race_true.extend(race.tolist())
        all_race_pred.extend(race_pred.tolist())

all_age_true = np.array(all_age_true)
all_age_pred = np.array(all_age_pred)

# Save for fairness
val_df = val_df.reset_index(drop=True)
val_df['age_pred'] = all_age_pred
val_df['age_error'] = np.abs(val_df['age'] - val_df['age_pred'])

# ================== METRICS ==================
mae = mean_absolute_error(all_age_true, all_age_pred)
within_5 = np.mean(np.abs(all_age_true - all_age_pred) <= 5) * 100
within_10 = np.mean(np.abs(all_age_true - all_age_pred) <= 10) * 100

gender_acc = accuracy_score(all_gender_true, all_gender_pred) * 100
gender_f1 = f1_score(all_gender_true, all_gender_pred) * 100
gender_auc = roc_auc_score(all_gender_true, all_gender_prob) * 100

race_acc = accuracy_score(all_race_true, all_race_pred) * 100
race_macro_f1 = f1_score(all_race_true, all_race_pred, average='macro') * 100

print("\n" + "=" * 70)
print("FINAL PUBLICATION-READY RESULTS")
print("=" * 70)
print(f"Age        → MAE: {mae:.3f} years | ±5: {within_5:.1f}% | ±10: {within_10:.1f}%")
print(f"Gender     → Acc: {gender_acc:.2f}% | F1: {gender_f1:.2f}% | AUC: {gender_auc:.3f}")
print(f"Ethnicity  → Acc: {race_acc:.2f}% | Macro-F1: {race_macro_f1:.2f}%")
print("=" * 70)

print("\nPer-Class Ethnicity:")
print(classification_report(all_race_true, all_race_pred,
                            target_names=["White", "Black", "Asian", "Indian", "Others"], digits=3))

# ================== FIGURE 8: CONFUSION MATRIX ==================
cm = confusion_matrix(all_race_true, all_race_pred)
plt.figure(figsize=(9,7))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', linewidths=1,
            xticklabels=["White", "Black", "Asian", "Indian", "Others"],
            yticklabels=["White", "Black", "Asian", "Indian", "Others"])
plt.title("Figure 8: Ethnicity Confusion Matrix", fontsize=16, fontweight='bold')
plt.ylabel("True Label")
plt.xlabel("Predicted Label")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=300, bbox_inches='tight')
plt.show()

# ================== FIGURE 9: FAIRNESS BIAS ==================
fig, ax = plt.subplots(1, 2, figsize=(14, 6))
val_df.groupby('gender_str')['age_error'].mean().plot(kind='bar', ax=ax[0], color=['#3498db', '#e74c3c'], edgecolor='black')
ax[0].set_title("Mean Absolute Age Error by Gender", fontsize=14, fontweight='bold')
ax[0].set_ylabel("MAE (years)")

val_df.groupby('race_str')['age_error'].mean().plot(kind='bar', ax=ax[1], color='skyblue', edgecolor='black')
ax[1].set_title("Mean Absolute Age Error by Ethnicity", fontsize=14, fontweight='bold')
ax[1].set_ylabel("MAE (years)")
ax[1].tick_params(axis='x', rotation=15)

plt.suptitle("Figure 9: Fairness Analysis – Age Prediction Bias Across Demographics", fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig("fairness_bias.png", dpi=300, bbox_inches='tight')
plt.show()

# ================== FIGURE 10: LEARNING CURVES (Bias-Variance) ==================
# Your actual logs from training
train_losses = [15.6523, 7.1077, 6.2825, 5.6336, 5.2599, 4.7624, 4.4228, 4.0373, 3.7130, 3.3191]
val_mae_list = [6.05, 5.24, 5.02, 5.00, 4.80, 5.60, 5.08, 4.91, 4.90, 4.93]

plt.figure(figsize=(10, 6))
plt.plot(range(1,11), train_losses, label="Training Loss", marker='o', linewidth=3, color='blue')
plt.plot(range(1,11), val_mae_list, label="Validation MAE", marker='s', linewidth=3, color='red')
plt.title("Figure 10: Learning Curves – Optimal Bias-Variance Trade-off", fontsize=16, fontweight='bold')
plt.xlabel("Epoch", fontsize=14)
plt.ylabel("Loss / MAE (years)", fontsize=14)
plt.legend(fontsize=14)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("learning_curves_bias_variance.png", dpi=300, bbox_inches='tight')
plt.show()

print("\nALL 3 FIGURES SAVED:")
print("• confusion_matrix.png")
print("• fairness_bias.png")
print("• learning_curves_bias_variance.png")
print("\nYour paper now has 10 professional figures. You are ready to publish king 👑")