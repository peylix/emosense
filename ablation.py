import os, random, time, gc
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, Input, regularizers
from tensorflow.keras.layers import (
    Conv2D,
    Dense,
    BatchNormalization,
    Dropout,
    MaxPooling2D,
    GlobalAveragePooling2D,
    GlobalMaxPooling2D,
    UpSampling2D,
    Reshape,
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping
import pandas as pd
import matplotlib.pyplot as plt

# Reuse constants from previous sections
IMAGE_SIZE = 48
N_CLASSES = 7
BATCH_SIZE = 32
CHANNELS = 3
BASE_LR = 1e-4
CLIPNORM = 1.0
EPOCHS = 200
SEEDS = [42, 123, 2025]
DATASET_PATH = "/content/drive/MyDrive/ck+/CK+48"


# Deterministic settings
def set_seed(seed=42, deterministic_gpu=False):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    if deterministic_gpu:
        os.environ["TF_DETERMINISTIC_OPS"] = "1"


# Dataset loading and partitioning
def get_dataset_partitions_tf(
    ds, train_split=0.8, val_split=0.1, test_split=0.1, shuffle=True, shuffle_size=10000
):
    assert (train_split + test_split + val_split) == 1

    ds_size = len(ds)

    if shuffle:
        ds = ds.shuffle(shuffle_size, seed=12)

    train_size = int(train_split * ds_size)
    val_size = int(val_split * ds_size)

    train_ds = ds.take(train_size)
    val_ds = ds.skip(train_size).take(val_size)
    test_ds = ds.skip(train_size).skip(val_size)

    return train_ds, val_ds, test_ds


# Load dataset
print(f"Loading dataset from: {DATASET_PATH}")
dataset = tf.keras.utils.image_dataset_from_directory(
    DATASET_PATH,
    label_mode="int",
    shuffle=True,
    image_size=(IMAGE_SIZE, IMAGE_SIZE),
    batch_size=BATCH_SIZE,
)
class_names = dataset.class_names
print(f"Found {len(class_names)} classes: {class_names}")

# Split dataset
train_ds, val_ds, test_ds = get_dataset_partitions_tf(dataset)
print(
    f"Dataset split complete: train={len(train_ds)}, val={len(val_ds)}, test={len(test_ds)} batches"
)


# Lightweight class weight calculation: directly use existing train_ds
def compute_class_weights_from_dataset(ds, n_classes):
    counts = np.zeros(n_classes, dtype=np.int64)
    for _, y in ds.unbatch():
        counts[int(y.numpy())] += 1
    total = counts.sum()
    weights = {
        i: float(total / (n_classes * max(1, counts[i]))) for i in range(n_classes)
    }
    return weights, counts


CLASS_WEIGHTS, CLASS_COUNTS = compute_class_weights_from_dataset(train_ds, N_CLASSES)
print("[Ablation] Class counts:", CLASS_COUNTS)
print("[Ablation] Class weights:", CLASS_WEIGHTS)

# —— Module implementation (supports toggle switches) ——


def adaptive_feature_recalibration(x, reduction_ratio=16, use_gap=True, use_gmp=True):
    channel = x.shape[-1]
    branches = []
    if use_gap:
        gap = GlobalAveragePooling2D()(x)
        branches.append(gap)
    if use_gmp:
        gmp = GlobalMaxPooling2D()(x)
        branches.append(gmp)
    if len(branches) == 0:
        # Enable GAP by default to maintain structural stability
        gap = GlobalAveragePooling2D()(x)
        branches.append(gap)
    shared1 = Dense(max(channel // reduction_ratio, 1), activation="relu")
    shared2 = Dense(channel, activation="sigmoid")
    att_vecs = [shared2(shared1(b)) for b in branches]
    att = layers.add(att_vecs) if len(att_vecs) > 1 else att_vecs[0]
    att = Reshape((1, 1, channel))(att)
    return layers.multiply([x, att])


def progressive_feature_fusion_fixed(feature1, feature2, use_attention=True):
    ch1, ch2 = feature1.shape[-1], feature2.shape[-1]
    C = int(max(ch1, ch2))
    if ch1 != C:
        feature1 = Conv2D(C, (1, 1), activation="relu")(feature1)
    if ch2 != C:
        feature2 = Conv2D(C, (1, 1), activation="relu")(feature2)
    feature2_up = UpSampling2D(size=(2, 2))(feature2)
    merged = layers.add([feature1, feature2_up])
    if not use_attention:
        return merged
    w = GlobalAveragePooling2D()(merged)
    w = Dense(C, activation="sigmoid")(w)
    w = Reshape((1, 1, C))(w)
    return layers.multiply([merged, w])


def build_model(cfg):
    inputs = Input(shape=(IMAGE_SIZE, IMAGE_SIZE, 3))
    x = inputs

    # Baseline simple CNN
    if cfg.get("baseline", False):
        x = Conv2D(32, 3, activation="relu", padding="same")(x)
        x = BatchNormalization()(x)
        x = MaxPooling2D()(x)
        x = Conv2D(64, 3, activation="relu", padding="same")(x)
        x = BatchNormalization()(x)
        x = MaxPooling2D()(x)
        x = Conv2D(128, 3, activation="relu", padding="same")(x)
        x = BatchNormalization()(x)
        x = GlobalAveragePooling2D()(x)
        x = Dense(64, activation="relu", kernel_regularizer=regularizers.l2(1e-2))(x)
        x = Dropout(0.4)(x)
        out = Dense(N_CLASSES, activation="softmax")(x)
        return models.Model(inputs, out)

    # Combined switches
    if cfg.get("only_afr", False):
        use_afr, use_pff = True, False
    elif cfg.get("only_pff", False):
        use_afr, use_pff = False, True
    else:
        use_afr = cfg.get("use_afr", True)
        use_pff = cfg.get("use_pff", True)

    afr_gap = cfg.get("afr_gap", True)
    afr_gmp = cfg.get("afr_gmp", True)
    pff_attention = cfg.get("pff_attention", True)

    # Stage 1
    x1 = Conv2D(32, (3, 3), activation="relu", padding="same")(x)
    x1 = BatchNormalization()(x1)
    if use_afr:
        x1 = adaptive_feature_recalibration(x1, use_gap=afr_gap, use_gmp=afr_gmp)
    x1p = MaxPooling2D()(x1)
    x1p = Dropout(0.2)(x1p)

    # Stage 2
    x2 = Conv2D(64, (3, 3), activation="relu", padding="same")(x1p)
    x2 = BatchNormalization()(x2)
    if use_afr:
        x2 = adaptive_feature_recalibration(x2, use_gap=afr_gap, use_gmp=afr_gmp)
    x2p = MaxPooling2D()(x2)
    x2p = Dropout(0.25)(x2p)

    # Stage 3
    x3 = Conv2D(128, (3, 3), activation="relu", padding="same")(x2p)
    x3 = BatchNormalization()(x3)
    if use_afr:
        x3 = adaptive_feature_recalibration(x3, use_gap=afr_gap, use_gmp=afr_gmp)

    feat = (
        progressive_feature_fusion_fixed(x2, x3, use_attention=pff_attention)
        if use_pff
        else x3
    )
    feat = Dropout(0.3)(feat)

    x = GlobalAveragePooling2D()(feat)
    x = Dense(64, activation="relu", kernel_regularizer=regularizers.l2(1e-2))(x)
    x = Dropout(0.4)(x)
    out = Dense(N_CLASSES, activation="softmax")(x)
    return models.Model(inputs, out)


def train_and_eval_once(cfg, seed):
    tf.keras.backend.clear_session()
    gc.collect()
    set_seed(seed)

    model = build_model(cfg)
    optimizer = Adam(
        learning_rate=BASE_LR, beta_1=0.9, beta_2=0.999, epsilon=1e-8, clipnorm=CLIPNORM
    )
    model.compile(
        optimizer=optimizer,
        loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=False),
        metrics=["accuracy"],
    )

    callbacks = [
        ReduceLROnPlateau(
            monitor="val_loss", factor=0.3, patience=3, min_lr=1e-8, verbose=0
        ),
        EarlyStopping(
            monitor="val_loss", patience=15, restore_best_weights=True, verbose=0
        ),
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        verbose=0,
        callbacks=callbacks,
        class_weight=CLASS_WEIGHTS,
    )

    loss, acc = model.evaluate(val_ds, verbose=0)
    actual_epochs = len(history.history["loss"])

    del model, optimizer, history
    tf.keras.backend.clear_session()
    gc.collect()

    return acc, loss, actual_epochs


# Out of 10 possible configurations, this experiment uses the 8 requested ones
CONFIGS = [
    (
        "AFRN (Baseline)",
        dict(
            use_afr=True, use_pff=True, afr_gap=True, afr_gmp=True, pff_attention=True
        ),
    ),
    (
        "w/o AFR",
        dict(
            use_afr=False,
            use_pff=True,
            afr_gap=False,
            afr_gmp=False,
            pff_attention=True,
        ),
    ),
    (
        "w/o PFF",
        dict(
            use_afr=True, use_pff=False, afr_gap=True, afr_gmp=True, pff_attention=False
        ),
    ),
    (
        "w/o GAP",
        dict(
            use_afr=True, use_pff=True, afr_gap=False, afr_gmp=True, pff_attention=True
        ),
    ),
    (
        "w/o GMP",
        dict(
            use_afr=True, use_pff=True, afr_gap=True, afr_gmp=False, pff_attention=True
        ),
    ),
    (
        "w/o PFF Attention",
        dict(
            use_afr=True, use_pff=True, afr_gap=True, afr_gmp=True, pff_attention=False
        ),
    ),
    ("Only AFR", dict(only_afr=True)),
    ("Only PFF", dict(only_pff=True)),
]

print("\n" + "=" * 60)
print("Starting ablation study (8 configurations × 3 seeds)...")
print("=" * 60)

results = {}
rows = []

for config_idx, (name, cfg) in enumerate(CONFIGS):
    print(f"\n[{config_idx + 1}/{len(CONFIGS)}] Testing configuration: {name}")
    print("-" * 40)
    accs, losses, epochs_list = [], [], []

    for s in SEEDS:
        print(f"  Training with seed {s}...", end=" ")
        start_time = time.time()
        acc, loss, epochs = train_and_eval_once(cfg, seed=s)
        accs.append(acc)
        losses.append(loss)
        epochs_list.append(epochs)
        elapsed = time.time() - start_time
        print(
            f"Complete! val_acc={acc:.4f}, val_loss={loss:.4f}, epochs={epochs}, time={elapsed:.1f}s"
        )
        rows.append(
            {
                "config": name,
                "seed": s,
                "val_acc": acc,
                "val_loss": loss,
                "epochs": epochs,
            }
        )
        gc.collect()

    results[name] = {
        "accs": accs,
        "losses": losses,
        "epochs": epochs_list,
        "acc_mean": float(np.mean(accs)),
        "acc_std": float(np.std(accs)),
        "loss_mean": float(np.mean(losses)),
        "loss_std": float(np.std(losses)),
        "epochs_mean": float(np.mean(epochs_list)),
    }
    print(
        f"  Summary: acc={results[name]['acc_mean']:.4f}±{results[name]['acc_std']:.4f}, "
        f"loss={results[name]['loss_mean']:.4f}±{results[name]['loss_std']:.4f}, "
        f"avg_epochs={results[name]['epochs_mean']:.1f}"
    )

# Save results
save_dir = "./figs"
os.makedirs(save_dir, exist_ok=True)

df = pd.DataFrame(rows)
df.to_csv(f"{save_dir}/ablation_results_8cfg.csv", index=False)
print(f"\nResults CSV saved: {save_dir}/ablation_results_8cfg.csv")

# Print summary
print("\n" + "=" * 80)
print("Experiment Summary Results (8 configurations)")
print("=" * 80)
print(
    f"{'Configuration':<22} {'Validation Accuracy':^20} {'Validation Loss':^20} {'Avg Epochs':^10}"
)
print("-" * 80)
for name, _ in CONFIGS:
    v = results[name]
    print(
        f"{name:<22} {v['acc_mean']:.4f}±{v['acc_std']:.4f}    "
        f"{v['loss_mean']:.4f}±{v['loss_std']:.4f}    "
        f"{v['epochs_mean']:.1f}"
    )

# Generate plots
labels = [k for k, _ in CONFIGS]
acc_means = [results[k]["acc_mean"] for k, _ in CONFIGS]
acc_stds = [results[k]["acc_std"] for k, _ in CONFIGS]
loss_means = [results[k]["loss_mean"] for k, _ in CONFIGS]
loss_stds = [results[k]["loss_std"] for k, _ in CONFIGS]

plt.style.use("seaborn-v0_8-darkgrid")
colors = plt.cm.Set3(np.linspace(0, 1, len(labels)))
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 6))

bars1 = ax1.bar(
    range(len(labels)),
    acc_means,
    yerr=acc_stds,
    capsize=5,
    alpha=0.8,
    color=colors,
    edgecolor="black",
    linewidth=1,
)
ax1.set_ylabel("Validation Accuracy", fontsize=12)
ax1.set_title("Ablation Study: Validation Accuracy", fontsize=14, fontweight="bold")
ax1.set_xticks(range(len(labels)))
ax1.set_xticklabels(labels, rotation=25, ha="right")
ax1.set_ylim(0, min(1.0, max(acc_means) + max(acc_stds) * 0.2))
ax1.grid(axis="y", alpha=0.3)
for bar, mean, std in zip(bars1, acc_means, acc_stds):
    ax1.text(
        bar.get_x() + bar.get_width() / 2,
        mean + std + 0.01,
        f"{mean:.3f}",
        ha="center",
        va="bottom",
        fontsize=9,
    )

bars2 = ax2.bar(
    range(len(labels)),
    loss_means,
    yerr=loss_stds,
    capsize=5,
    alpha=0.8,
    color=colors,
    edgecolor="black",
    linewidth=1,
)
ax2.set_ylabel("Validation Loss", fontsize=12)
ax2.set_title("Ablation Study: Validation Loss", fontsize=14, fontweight="bold")
ax2.set_xticks(range(len(labels)))
ax2.set_xticklabels(labels, rotation=25, ha="right")
ax2.set_ylim(0, max(loss_means) + max(loss_stds) * 0.2)
ax2.grid(axis="y", alpha=0.3)
for bar, mean, std in zip(bars2, loss_means, loss_stds):
    ax2.text(
        bar.get_x() + bar.get_width() / 2,
        mean + std + 0.05,
        f"{mean:.3f}",
        ha="center",
        va="bottom",
        fontsize=9,
    )

plt.tight_layout()
fig_path = f"{save_dir}/ablation_results_8cfg.png"
plt.savefig(fig_path, dpi=300, bbox_inches="tight")
plt.show()
print(f"Figure saved: {fig_path}")
