# odl_plddc.py
"""
ODL-PLDDC: Optimal Deep Learning-based Potato Leaf Disease Detection and Classification
--------------------------------------------------------------------------------------
Pipeline (lightweight, training-ready):
1) Background removal (proxy for U2Net): simple foreground masking in HSV
2) Image enhancement (proxy for SRGAN): bicubic upscaling
3) Segmentation: HSV thresholding + color-index difference
4) Classification: SSD-style multi-scale feature fusion CNN
5) Optimizer: RMSprop
6) Metrics: Accuracy, Precision, Recall, F1-score, Specificity, MCC

This code provides a self-contained training/evaluation script.
Point --data_dir to a folder with class-subfolders, e.g.:
data_dir/
  healthy/
    img1.jpg
    ...
  early_blight/
  late_blight/

Citations to the manuscript provided by the user:
- Core pipeline idea and components 【7†source】
"""

import os
import sys
import math
import json
import time
import glob
import random
import argparse
from typing import Tuple, List

import numpy as np
import cv2

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.optimizers import RMSprop
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, CSVLogger

# ---------------------------
# Utility: Determinism
# ---------------------------
def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)

# ---------------------------
# Stage 1: Background Removal (U2Net proxy)
# ---------------------------
def remove_background_hsv(img: np.ndarray) -> np.ndarray:
    """Simple green-ish mask to keep leaf-like pixels (proxy for U2Net)."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    # Broad green range; adjust as needed
    lower = np.array([25, 30, 20], dtype=np.uint8)
    upper = np.array([95, 255, 255], dtype=np.uint8)
    mask = cv2.inRange(hsv, lower, upper)
    # Morphological clean-up
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    fg = cv2.bitwise_and(img, img, mask=mask)
    return fg

# ---------------------------
# Stage 2: Enhancement (SRGAN proxy)
# ---------------------------
def enhance_bicubic(img: np.ndarray, scale: float = 1.5) -> np.ndarray:
    """Bicubic upscaling as a lightweight stand-in for SRGAN super-resolution."""
    h, w = img.shape[:2]
    new_w, new_h = max(1, int(w * scale)), max(1, int(h * scale))
    return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_CUBIC)

# ---------------------------
# Stage 3: Segmentation (Threshold + Color Index)
# ---------------------------
def segment_leaf(img: np.ndarray) -> np.ndarray:
    """Combine HSV thresholding with a simple color-index difference (G - R) normalization."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    lower = np.array([25, 30, 20], dtype=np.uint8)
    upper = np.array([95, 255, 255], dtype=np.uint8)
    mask_hsv = cv2.inRange(hsv, lower, upper)

    b, g, r = cv2.split(img.astype(np.float32) + 1e-6)
    cid = (g - r) / (g + r)  # normalized green-red difference
    cid = (cid - cid.min()) / (cid.max() - cid.min() + 1e-6)
    _, mask_cid = cv2.threshold((cid * 255).astype(np.uint8), 80, 255, cv2.THRESH_BINARY)

    mask = cv2.bitwise_and(mask_hsv, mask_cid)
    segmented = cv2.bitwise_and(img, img, mask=mask)
    return segmented

# ---------------------------
# Data Pipeline
# ---------------------------
def list_images(data_dir: str, exts=(".jpg", ".jpeg", ".png", ".bmp")) -> List[Tuple[str, int]]:
    classes = sorted([d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))])
    idx_map = {c: i for i, c in enumerate(classes)}
    items = []
    for c in classes:
        for ext in exts:
            items.extend([(p, idx_map[c]) for p in glob.glob(os.path.join(data_dir, c, f"*{ext}"))])
    random.shuffle(items)
    return items, classes

def preprocess_image(path: str, target_size: Tuple[int, int]) -> np.ndarray:
    img = cv2.imread(path)
    if img is None:
        raise ValueError(f"Failed to read image: {path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Pipeline stages
    fg = remove_background_hsv(cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    enh = enhance_bicubic(fg, scale=1.5)
    seg = segment_leaf(enh)

    seg = cv2.cvtColor(seg, cv2.COLOR_BGR2RGB)
    seg = cv2.resize(seg, target_size, interpolation=cv2.INTER_AREA)
    seg = seg.astype(np.float32) / 255.0
    return seg

def make_tf_dataset(items: List[Tuple[str, int]],
                    img_size: Tuple[int, int],
                    num_classes: int,
                    batch_size: int,
                    augment: bool = True) -> tf.data.Dataset:
    paths = [p for p, _ in items]
    labels = [y for _, y in items]

    def _load(path, label):
        path = path.decode("utf-8")
        img = preprocess_image(path, img_size)
        return img, tf.one_hot(label, num_classes)

    def _py_load(path, label):
        img, y = tf.numpy_function(_load, [path, label], [tf.float32, tf.float32])
        img.set_shape((*img_size, 3))
        y.set_shape((num_classes,))
        return img, y

    ds = tf.data.Dataset.from_tensor_slices((np.array(paths), np.array(labels, dtype=np.int32)))
    ds = ds.shuffle(buffer_size=min(1000, len(paths)), reshuffle_each_iteration=True)

    ds = ds.map(_py_load, num_parallel_calls=tf.data.AUTOTUNE)

    if augment:
        ds = ds.map(lambda x,y: (data_augment(x), y), num_parallel_calls=tf.data.AUTOTUNE)

    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds

def data_augment(x: tf.Tensor) -> tf.Tensor:
    x = tf.image.random_flip_left_right(x)
    x = tf.image.random_brightness(x, max_delta=0.1)
    x = tf.image.random_contrast(x, lower=0.9, upper=1.1)
    return x

# ---------------------------
# Model: SSD-style Multi-Scale Feature Fusion (compact CNN)
# ---------------------------
def conv_bn_relu(x, f, k=3, s=1):
    x = layers.Conv2D(f, k, strides=s, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    return x

def build_mff_ssd_classifier(input_shape=(300, 300, 3), num_classes=3) -> tf.keras.Model:
    inputs = layers.Input(shape=input_shape)
    # Stem
    x = conv_bn_relu(inputs, 32, 3, 2)  # 150x150
    x = conv_bn_relu(x, 64, 3, 1)
    x = layers.MaxPooling2D()(x)        # 75x75

    # Block A
    a1 = conv_bn_relu(x, 64, 3, 1)
    a2 = conv_bn_relu(a1, 64, 3, 1)
    a_out = layers.MaxPooling2D()(a2)   # 37x37

    # Block B
    b1 = conv_bn_relu(a_out, 128, 3, 1)
    b2 = conv_bn_relu(b1, 128, 3, 1)
    b_out = layers.MaxPooling2D()(b2)   # 18x18

    # Block C
    c1 = conv_bn_relu(b_out, 256, 3, 1)
    c2 = conv_bn_relu(c1, 256, 3, 1)
    c_out = layers.MaxPooling2D()(c2)   # 9x9

    # Multi-Feature Fusion (Conv4_3 ~ Conv5_3 proxy): upsample deeper map and concat with shallower
    up_c = layers.UpSampling2D(size=(2, 2), interpolation="bilinear")(c_out)  # 18x18
    mff1 = layers.Concatenate()([b_out, up_c])  # channel concat
    mff1 = conv_bn_relu(mff1, 256, 1, 1)

    up_b = layers.UpSampling2D(size=(2, 2), interpolation="bilinear")(mff1)   # 36x36
    mff2 = layers.Concatenate()([a_out, up_b])
    mff2 = conv_bn_relu(mff2, 256, 1, 1)

    # Prediction head (global avg pooling + dense)
    p = layers.GlobalAveragePooling2D()(mff2)
    p = layers.Dropout(0.3)(p)
    outputs = layers.Dense(num_classes, activation="softmax")(p)

    model = models.Model(inputs, outputs, name="MFF_SSD_Classifier")
    return model

# ---------------------------
# Metrics
# ---------------------------
def compute_metrics(y_true: np.ndarray, y_pred_probs: np.ndarray):
    y_pred = np.argmax(y_pred_probs, axis=1)
    y_true = np.argmax(y_true, axis=1)

    # For multi-class, compute macro metrics by averaging per-class
    num_classes = int(np.max(y_true)) + 1
    eps = 1e-9
    precisions, recalls, f1s, specs = [], [], [], []

    mcc_numer = 0.0
    mcc_denom = 0.0

    for c in range(num_classes):
        tp = np.sum((y_true == c) & (y_pred == c))
        tn = np.sum((y_true != c) & (y_pred != c))
        fp = np.sum((y_true != c) & (y_pred == c))
        fn = np.sum((y_true == c) & (y_pred != c))

        precision = tp / (tp + fp + eps)
        recall = tp / (tp + fn + eps)
        specificity = tn / (tn + fp + eps)
        f1 = 2 * precision * recall / (precision + recall + eps)

        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)
        specs.append(specificity)

    # Macro-average
    precision_macro = float(np.mean(precisions))
    recall_macro = float(np.mean(recalls))
    f1_macro = float(np.mean(f1s))
    specificity_macro = float(np.mean(specs))

    # MCC (multi-class)
    # Computed from confusion matrix
    K = num_classes
    cm = np.zeros((K, K), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1

    t_sum = np.sum(cm, axis=1)
    p_sum = np.sum(cm, axis=0)
    n = np.sum(cm)
    c = np.trace(cm)

    mcc_denom = math.sqrt((n**2 - np.sum(p_sum**2)) * (n**2 - np.sum(t_sum**2))) + 1e-12
    mcc = ((c * n) - np.dot(t_sum, p_sum)) / mcc_denom

    return {
        "precision_macro": precision_macro,
        "recall_macro": recall_macro,
        "f1_macro": f1_macro,
        "specificity_macro": specificity_macro,
        "mcc": float(mcc),
    }

# ---------------------------
# Train / Eval
# ---------------------------
def split_dataset(items: List[Tuple[str, int]], val_ratio=0.15, test_ratio=0.15):
    n = len(items)
    n_test = int(n * test_ratio)
    n_val = int(n * val_ratio)
    test_items = items[:n_test]
    val_items = items[n_test:n_test+n_val]
    train_items = items[n_test+n_val:]
    return train_items, val_items, test_items

def main():
    parser = argparse.ArgumentParser(description="ODL-PLDDC (compact) training script")
    parser.add_argument("--data_dir", type=str, required=True, help="Root directory with class-subfolders")
    parser.add_argument("--img_size", type=int, default=300, help="Model input size (square)")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", type=str, default="./odl_plddc_runs")
    args = parser.parse_args()

    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    print("[INFO] Scanning dataset...")
    items, classes = list_images(args.data_dir)
    if len(items) < 10:
        raise RuntimeError("Not enough images found. Ensure data_dir has class subfolders with images.")

    train_items, val_items, test_items = split_dataset(items)
    num_classes = len(classes)
    img_size = (args.img_size, args.img_size)

    print(f"[INFO] Classes: {classes}")
    print(f"[INFO] Train/Val/Test sizes: {len(train_items)}/{len(val_items)}/{len(test_items)}")

    print("[INFO] Building datasets...")
    train_ds = make_tf_dataset(train_items, img_size, num_classes, args.batch_size, augment=True)
    val_ds = make_tf_dataset(val_items, img_size, num_classes, args.batch_size, augment=False)
    test_ds = make_tf_dataset(test_items, img_size, num_classes, args.batch_size, augment=False)

    print("[INFO] Building model...")
    model = build_mff_ssd_classifier(input_shape=(*img_size, 3), num_classes=num_classes)
    model.compile(optimizer=RMSprop(learning_rate=args.lr),
                  loss="categorical_crossentropy",
                  metrics=["accuracy"])
    model.summary()

    ckpt_path = os.path.join(args.output_dir, "best_model.keras")
    callbacks = [
        EarlyStopping(monitor="val_accuracy", patience=5, restore_best_weights=True),
        ModelCheckpoint(ckpt_path, monitor="val_accuracy", save_best_only=True, verbose=1),
        CSVLogger(os.path.join(args.output_dir, "training_log.csv"))
    ]

    print("[INFO] Training...")
    history = model.fit(train_ds, validation_data=val_ds, epochs=args.epochs, callbacks=callbacks)

    print("[INFO] Evaluating on test set...")
    y_true_all, y_pred_all = [], []
    for xb, yb in test_ds:
        pb = model.predict(xb, verbose=0)
        y_true_all.append(yb.numpy())
        y_pred_all.append(pb)
    y_true_all = np.concatenate(y_true_all, axis=0)
    y_pred_all = np.concatenate(y_pred_all, axis=0)

    metrics = compute_metrics(y_true_all, y_pred_all)

    # Save results
    results_path = os.path.join(args.output_dir, "results.json")
    with open(results_path, "w") as f:
        json.dump({
            "classes": classes,
            "metrics": metrics
        }, f, indent=2)

    print("[RESULTS]")
    print(json.dumps(metrics, indent=2))
    print(f"Saved best model to: {ckpt_path}")
    print(f"Saved metrics to: {results_path}")

if __name__ == "__main__":
    main()
