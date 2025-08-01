import cv2
import numpy as np
import os
import math
import torch
from torchvision import transforms
from PIL import Image

# Mapping of folders to conditional values
SHAPE_MAP = {
    "sized_squares": 0,
    "sized_rectangles": 1
}

FILL_MAP = {
    "unfilled": 0,
    "filled": 1
}



def estimate_border_thickness(binary_img):
    contours, _ = cv2.findContours(binary_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 1

    cnt = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(cnt)

    outer_area = w * h
    shape_mask = np.zeros_like(binary_img)
    cv2.drawContours(shape_mask, [cnt], -1, 255, -1)
    filled_area = np.sum(shape_mask > 0)

    # thickness = difference between bounding box and shape
    border_thickness = outer_area - filled_area
    try:
        thickness = int(border_thickness / 100)  # Normalize for embedding (categorical)
    except Exception as e:
        print("Error estimating thickness: ", e)
        thickness = 1
    return thickness


def extract_labels_from_path(image_path):
    """
    Given a path like /…/<fill>/<shape>/<split>/img.bmp,
    returns (fill_label, shape_label).
    """
    """
    parts = image_path.replace("\\", "/").split("/")
    # pick fill from -4 and shape from -3
    fill_name  = parts[-4]
    shape_name = parts[-3]
    return FILL_MAP[fill_name], SHAPE_MAP[shape_name]"""
    # Normalize separators
    parts = image_path.replace("\\", "/").split("/")

    # Locate 'train' / 'val' / 'test' in the path
    splits = {"train", "val", "test"}
    for i, seg in enumerate(parts):
        if seg in splits and i >= 1:
            category = parts[i - 1]  # e.g. "sized_rectangles_filled"
            break
    else:
        raise KeyError(f"No split folder (train/val/test) found in path: {image_path}")

    # category is "<shape>_<fill>", e.g. "sized_squares_filled"
    cat_parts = category.split("_")
    if len(cat_parts) < 2:
        raise KeyError(f"Unexpected category folder name: {category}")

    fill_name  = cat_parts[-1]                     # "filled" or "unfilled"
    shape_name = "_".join(cat_parts[:-1])          # "sized_squares" or "sized_rectangles"

    if fill_name not in FILL_MAP:
        raise KeyError(f"Unknown fill '{fill_name}' in {category}")
    if shape_name not in SHAPE_MAP:
        raise KeyError(f"Unknown shape '{shape_name}' in {category}")

    return FILL_MAP[fill_name], SHAPE_MAP[shape_name]

def preprocess_image(image_path, target_size = (512, 512)):
    try:
        img = Image.open(image_path).convert("L")
        img = img.resize(target_size)
        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        img = cv2.resize(img, target_size)
        img_tensor = transforms.ToTensor()(img)

        img = np.stack([img] * 3, axis = -1)

        _, binary_img = cv2.threshold(img[:, :, 0], 128, 255, cv2.THRESH_BINARY)
        binary_img = (img_tensor.squeeze().numpy() > 0.5).astype("uint8")*255
        border_thickness = estimate_border_thickness(binary_img)
        img_tensor = transforms.ToTensor()(Image.fromarray(img))

        fill_label, shape_label = extract_labels_from_path(image_path)
        return img_tensor, border_thickness, fill_label, shape_label
    
    except Exception as e:
        print(f"[ERROR] preprocessing failed for {image_path}: {e}")

        return torch.zeroes(3, *target_size), 1, 0, 0


