import os
import cv2
import numpy as np
import shutil
import pandas as pd
from sklearn.cluster import KMeans
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input


# CONFIGURATION

IMAGE_DIR = "dataset/images"
LABELS_CSV = "dataset/images/labels.csv"  
OUTPUT_DIR = "output"
IMG_SIZE = 224
N_CLUSTERS = 2

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp")


# LOAD MODEL (Feature Extractor)

print("[INFO] Loading MobileNetV2...")
model = MobileNetV2(
    weights="imagenet",
    include_top=False,
    pooling="avg",
    input_shape=(IMG_SIZE, IMG_SIZE, 3)
)


# LOAD IMAGES & EXTRACT FEATURES

features = []
image_names = []

print("[INFO] Processing images...")

for img_name in os.listdir(IMAGE_DIR):
    if img_name.lower().endswith(IMAGE_EXTENSIONS):
        img_path = os.path.join(IMAGE_DIR, img_name)

        img = cv2.imread(img_path)
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        img = np.expand_dims(img, axis=0)
        img = preprocess_input(img)

        feature_vector = model.predict(img, verbose=0)
        features.append(feature_vector.flatten())
        image_names.append(img_name)

features = np.array(features)

print(f"[INFO] Feature extraction completed for {len(features)} images.")


# K-MEANS CLUSTERING

print("[INFO] Applying K-means clustering...")

kmeans = KMeans(n_clusters=N_CLUSTERS, random_state=42)
cluster_labels = kmeans.fit_predict(features)

print("[INFO] Clustering completed.")


# CREATE OUTPUT FOLDERS

for i in range(N_CLUSTERS):
    os.makedirs(os.path.join(OUTPUT_DIR, f"cluster_{i}"), exist_ok=True)


# SAVE IMAGES TO CLUSTERS

for img_name, label in zip(image_names, cluster_labels):
    src = os.path.join(IMAGE_DIR, img_name)
    dst = os.path.join(OUTPUT_DIR, f"cluster_{label}", img_name)
    shutil.copy(src, dst)

print("[INFO] Images saved into output clusters.")


# LOAD LABELS FOR EVALUATION

if os.path.exists(LABELS_CSV):
    print("[INFO] labels.csv found (used only for evaluation).")
    labels_df = pd.read_csv(LABELS_CSV)
    print(labels_df.head())

print("\nRK-net execution completed successfully ✅")
