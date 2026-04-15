import os
import shutil
import pandas as pd
from sklearn.model_selection import train_test_split

# Paths
IMAGE_DIR = "output/cluster_1"
CSV_PATH = "dataset/labels.csv"
OUTPUT_DIR = "dataset_split_rknet"

# Create output folders
for split in ["train", "test"]:
    for cls in ["cancer", "normal"]:
        os.makedirs(os.path.join(OUTPUT_DIR, split, cls), exist_ok=True)

# Load labels
df = pd.read_csv(CSV_PATH)

# Split data
train_df, test_df = train_test_split(
    df,
    test_size=0.2,
    stratify=df["cancer"],
    random_state=42
)

def copy_images(dataframe, split):
    for _, row in dataframe.iterrows():
        img_name = row["Name"]
        label = row["cancer"]

        src = os.path.join(IMAGE_DIR, img_name)

        if label == 1:
            dst = os.path.join(OUTPUT_DIR, split, "cancer", img_name)
        else:
            dst = os.path.join(OUTPUT_DIR, split, "normal", img_name)

        if os.path.exists(src):
            shutil.copy(src, dst)

# Copy images
copy_images(train_df, "train")
copy_images(test_df, "test")

print("Dataset split completed successfully.")
print(f"Training samples: {len(train_df)}")
print(f"Testing samples: {len(test_df)}")
