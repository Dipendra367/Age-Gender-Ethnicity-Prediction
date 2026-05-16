# ========================
# FINAL WORKING SCRIPT
# ========================
import os
import glob
from PIL import Image
from tqdm import tqdm
import pandas as pd
import random
import matplotlib.pyplot as plt

# Your UTKFace folder is now here → same as your project
dataset_dir = "UTKFace"   # THIS IS CORRECT NOW

# Check if images are directly inside or one level deeper
direct_paths = glob.glob(os.path.join(dataset_dir, "*.jpg"))
if len(direct_paths) < 1000:
    # Most common case: images are inside a subfolder
    subfolders = os.listdir(dataset_dir)
    print("Images probably inside subfolder. Found subfolders:", subfolders)
    dataset_dir = os.path.join(dataset_dir, subfolders[0])  # take first subfolder
    print(f"Using path: {dataset_dir}")

image_paths = glob.glob(os.path.join(dataset_dir, "*.jpg"))
print(f"Total images found: {len(image_paths):,}")

# Parse labels
def parse(fn):
    try:
        name = os.path.basename(fn).split("_")
        age = int(name[0])
        gender = int(name[1])   # 0=male, 1=female
        race = int(name[2])     # 0=White, 1=Black, 2=Asian, 3=Indian, 4=Others
        if 0 <= age <= 120 and gender in [0,1] and race in [0,1,2,3,4]:
            return {"age": age, "gender": gender, "race": race, "path": fn}
    except:
        pass
    return None

data = []
for path in tqdm(image_paths, desc="Loading data"):
    label = parse(path)
    if label:
        data.append(label)

df = pd.DataFrame(data)
print(f"\nSUCCESS: {len(df):,} images loaded and labeled! 🎉")
print("\nRace distribution:")
print(df['race'].value_counts().sort_index().to_string()
      .replace("0", "0 White")
      .replace("1", "1 Black")
      .replace("2", "2 Asian")
      .replace("3", "3 Indian")
      .replace("4", "4 Others"))

# Save for future use
df.to_csv("utkface_labels.csv", index=False)
print("\nSaved → utkface_labels.csv")

# Show 15 random faces
plt.figure(figsize=(15, 9))
for i in range(15):
    plt.subplot(3, 5, i+1)
    idx = random.randint(0, len(df)-1)
    row = df.iloc[idx]
    img = Image.open(row['path'])
    title = f"{row['age']}y | {'♀' if row['gender'] else '♂'} | {['White','Black','Asian','Indian','Others'][row['race']]}"
    plt.imshow(img)
    plt.title(title, fontsize=12)
    plt.axis('off')
plt.suptitle("Your UTKFace Dataset is READY 🔥", fontsize=18)
plt.tight_layout()
plt.show()

print("\nBRO WE ARE OFFICIALLY READY!")
print("Next → I drop the monster EDA + training + webcam + upload demo")