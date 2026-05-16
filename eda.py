# ========================================
# ULTIMATE PAPER-READY EDA – SEPARATE FIGURES
# ========================================
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from PIL import Image
import os
import random

# Create folder for figures
os.makedirs("eda_figures", exist_ok=True)

# Load data
df = pd.read_csv("utkface_labels.csv")
df['Gender'] = df['gender'].map({0: 'Male', 1: 'Female'})
df['Ethnicity'] = df['race'].map({0: 'White', 1: 'Black', 2: 'Asian', 3: 'Indian', 4: 'Others'})

print(f"Total samples: {len(df):,}")
print("\nEthnicity distribution:")
print(df['Ethnicity'].value_counts().sort_index())

sns.set_style("whitegrid")
sns.set_palette("husl")

# ==================== FIG 1: Age Distribution ====================
plt.figure(figsize=(10, 6))
sns.histplot(df['age'], bins=60, kde=True, color='#3498db', linewidth=2)
plt.title(f"Age Distribution (Mean: {df['age'].mean():.1f} ± {df['age'].std():.1f})", fontsize=16, fontweight='bold')
plt.xlabel("Age", fontsize=14)
plt.ylabel("Count", fontsize=14)
plt.tight_layout()
plt.savefig("eda_figures/1_age_distribution.png", dpi=300, bbox_inches='tight')
plt.show()

# ==================== FIG 2: Gender Distribution ====================
plt.figure(figsize=(8, 6))
df['Gender'].value_counts().plot.pie(autopct='%1.1f%%', colors=['#3498db', '#e74c3c'], textprops={'fontsize': 16}, startangle=90)
plt.title("Gender Distribution", fontsize=16, fontweight='bold')
plt.ylabel('')
plt.tight_layout()
plt.savefig("eda_figures/2_gender_pie.png", dpi=300, bbox_inches='tight')
plt.show()

# ==================== FIG 3: Ethnicity Distribution ====================
plt.figure(figsize=(10, 6))
order = ['White', 'Black', 'Asian', 'Indian', 'Others']
counts = df['Ethnicity'].value_counts()[order]
sns.barplot(x=counts.index, y=counts.values, palette="viridis")
plt.title("Ethnicity Distribution", fontsize=16, fontweight='bold')
plt.ylabel("Count", fontsize=14)
for i, v in enumerate(counts.values):
    plt.text(i, v + 100, str(v), ha='center', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig("eda_figures/3_ethnicity_bar.png", dpi=300, bbox_inches='tight')
plt.show()

# ==================== FIG 4: Age by Gender ====================
plt.figure(figsize=(8, 6))
sns.boxplot(x='Gender', y='age', data=df, palette=['#3498db', '#e74c3c'])
plt.title("Age Distribution by Gender", fontsize=16, fontweight='bold')
plt.xlabel("Gender", fontsize=14)
plt.ylabel("Age", fontsize=14)
plt.tight_layout()
plt.savefig("eda_figures/4_age_by_gender.png", dpi=300, bbox_inches='tight')
plt.show()

# ==================== FIG 5: Age by Ethnicity ====================
plt.figure(figsize=(12, 6))
sns.violinplot(x='Ethnicity', y='age', data=df, order=order, palette="Set2", linewidth=2)
plt.title("Age Distribution by Ethnicity", fontsize=16, fontweight='bold')
plt.xlabel("Ethnicity", fontsize=14)
plt.ylabel("Age", fontsize=14)
plt.tight_layout()
plt.savefig("eda_figures/5_age_by_ethnicity.png", dpi=300, bbox_inches='tight')
plt.show()

# ==================== FIG 6: Gender × Ethnicity Heatmap ====================
plt.figure(figsize=(10, 6))
cross = pd.crosstab(df['Gender'], df['Ethnicity'])[order]
sns.heatmap(cross, annot=True, fmt='d', cmap="YlGnBu", linewidths=1, cbar_kws={'label': 'Count'})
plt.title("Gender × Ethnicity Crosstab", fontsize=16, fontweight='bold')
plt.xlabel("Ethnicity", fontsize=14)
plt.ylabel("Gender", fontsize=14)
plt.tight_layout()
plt.savefig("eda_figures/6_gender_ethnicity_heatmap.png", dpi=300, bbox_inches='tight')
plt.show()

# ==================== FIG 7: Sample Faces Grid ====================
plt.figure(figsize=(15, 8))
plt.suptitle("Sample Faces from Each Ethnicity", fontsize=20, fontweight='bold', y=0.95)

for i, eth in enumerate(order):
    plt.subplot(2, 3, i+1)
    sample = df[df['Ethnicity'] == eth].sample(1).iloc[0]
    img = Image.open(sample['path'])
    plt.imshow(img)
    plt.title(f"{eth}\n{sample['age']} years, {sample['Gender']}", fontsize=14)
    plt.axis('off')

plt.tight_layout()
plt.savefig("eda_figures/7_sample_faces_grid.png", dpi=300, bbox_inches='tight')
plt.show()

print("\nEDA COMPLETE BRO! 🔥")
print("All 7 professional figures saved in 'eda_figures/' folder")
print("Perfect for paper, GitHub README, or portfolio!")