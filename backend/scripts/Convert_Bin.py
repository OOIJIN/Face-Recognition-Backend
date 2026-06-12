import numpy as np
import cv2
import os
import csv

BIN_FOLDER = "../Dataset/Face/eval"
OUTPUT_FOLDER = "../Dataset/Face/dataset"

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

label_records = []

for bin_file in os.listdir(BIN_FOLDER):

    if not bin_file.endswith(".bin"):
        continue

    path = os.path.join(BIN_FOLDER, bin_file)
    print("Processing:", bin_file)

    data = np.load(path, allow_pickle=True, encoding='bytes')

    images = data[0]
    labels = data[1]

    base = bin_file.replace(".bin", "")

    pair_index = 0

    for i, img in enumerate(images):

        # ----- UNIVERSAL CONVERTER -----
        if isinstance(img, bytes):
            jpg = np.frombuffer(img, dtype=np.uint8)
        elif isinstance(img, np.ndarray):
            jpg = img.astype(np.uint8)
        else:
            jpg = np.array(img, dtype=np.uint8)

        label = labels[pair_index]

        filename = f"{base}_img_{i}_pair_{pair_index}_label_{label}.jpg"
        save_path = os.path.join(OUTPUT_FOLDER, filename)

        cv2.imwrite(save_path, jpg)

        label_records.append([filename, label])

        if i % 2 == 1:
            pair_index += 1


# SAVE CSV
with open(os.path.join(OUTPUT_FOLDER, "labels.csv"), "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["filename", "pair_label"])
    writer.writerows(label_records)

print("✅ DONE!")
