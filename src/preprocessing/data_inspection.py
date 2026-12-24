# ============================================================
# GestureX AI
# Notebook 01 : Dataset Exploration
# ============================================================

"""
Author  : Vamshi
Project : GestureX AI

Objective
---------
Explore and understand the NUS Hand Posture Dataset before
building the preprocessing pipeline.

This notebook will answer:

1. How many classes?
2. How many images?
3. Image size?
4. Image format?
5. Are there corrupted images?
6. Are the classes balanced?
"""

from pathlib import Path
from collections import Counter

import os
import random

import numpy as np
import pandas as pd

from PIL import Image

import matplotlib.pyplot as plt

DATASET_PATH = Path(
    "dataset/raw/NUS Hand Posture dataset-II/Hand Postures"
)

print(DATASET_PATH)

print("Dataset Exists :", DATASET_PATH.exists())

print("\nFolders\n")

for folder in sorted(DATASET_PATH.iterdir()):
    if folder.is_dir():
        print(folder.name)


class_distribution = {}

total_images = 0

for folder in sorted(DATASET_PATH.iterdir()):

    if folder.is_dir():

        image_count = len(list(folder.glob("*.jpg")))

        class_distribution[folder.name] = image_count

        total_images += image_count

print(f"Total Images : {total_images}")

print()

for key, value in class_distribution.items():
    print(f"{key:<5} {value}")


plt.figure(figsize=(8,4))

plt.bar(
    class_distribution.keys(),
    class_distribution.values()
)

plt.title("Class Distribution")

plt.xlabel("Gesture Class")

plt.ylabel("Number of Images")

plt.show()

fig, axes = plt.subplots(
    2,
    5,
    figsize=(15,6)
)

axes = axes.flatten()

folders = sorted(
    [
        f for f in DATASET_PATH.iterdir()
        if f.is_dir()
    ]
)

for ax, folder in zip(axes, folders):

    image_path = random.choice(
        list(folder.glob("*.jpg"))
    )

    image = Image.open(image_path)

    ax.imshow(image)

    ax.set_title(folder.name)

    ax.axis("off")

plt.tight_layout()

plt.show()

resolution_counter = Counter()

for folder in DATASET_PATH.iterdir():

    if folder.is_dir():

        for image_path in folder.glob("*.jpg"):

            image = Image.open(image_path)

            resolution_counter[image.size] += 1

print(resolution_counter)

format_counter = Counter()

for folder in DATASET_PATH.iterdir():

    if folder.is_dir():

        for image_path in folder.glob("*.jpg"):

            image = Image.open(image_path)

            format_counter[image.format] += 1

print(format_counter)

print("="*50)

print("DATASET SUMMARY")

print("="*50)

print(f"Classes            : {len(class_distribution)}")

print(f"Total Images       : {total_images}")

print(f"Image Resolution   : {list(resolution_counter.keys())[0]}")

print(f"Image Format       : {list(format_counter.keys())[0]}")

print("\nDataset inspection completed successfully.")

