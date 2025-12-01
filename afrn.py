"""
AFRN for Facial Emotion Recognition
"""

import numpy as np
import pandas as pd
import cv2
import glob as gb
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import Input, regularizers, layers, models
from tensorflow.keras.layers import (
    Conv2D, Dense, BatchNormalization, Dropout, MaxPooling2D,
    GlobalAveragePooling2D, GlobalMaxPooling2D, UpSampling2D,
    Reshape, add, multiply
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import gradio as gr

# Kaggle data source (comment out if not using Kaggle)
# import kagglehub
# shawon10_ckplus_path = kagglehub.dataset_download('shawon10/ckplus')
# print('Data source import complete.')


# Constants
BATCH_SIZE = 32
IMAGE_SIZE = 48
CHANNELS = 3
DATASET_PATH = ""  # Update this path as needed


# Dataset utility functions
def get_dataset_partitions_tf(ds, train_split=0.8, val_split=0.1, test_split=0.1, shuffle=True, shuffle_size=10000):
    """Split the dataset into train/validation/test partitions."""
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


def load_dataset(dataset_path, image_size, batch_size):
    """Load dataset from directory."""
    dataset = tf.keras.utils.image_dataset_from_directory(
        dataset_path,
        label_mode='int',
        shuffle=True,
        image_size=(image_size, image_size),
        batch_size=batch_size
    )
    return dataset


def prepare_datasets(dataset):
    """Prepare train, validation, and test datasets with caching and prefetching."""
    train_ds, val_ds, test_ds = get_dataset_partitions_tf(dataset)

    train_ds = train_ds.cache().shuffle(1000).prefetch(tf.data.AUTOTUNE)
    val_ds = val_ds.cache().prefetch(tf.data.AUTOTUNE)
    test_ds = test_ds.cache().prefetch(tf.data.AUTOTUNE)

    return train_ds, val_ds, test_ds


def compute_class_weights(train_ds):
    """Compute class weights from training dataset."""
    labels_list = []

    for images, labels in train_ds:
        labels_list.extend(labels.numpy())

    labels_array = np.array(labels_list)

    class_weights = compute_class_weight(
        class_weight='balanced',
        classes=np.unique(labels_array),
        y=labels_array
    )
    class_weights_dict = dict(enumerate(class_weights))

    return class_weights_dict, labels_array


def plot_class_distribution(class_names, labels_array):
    """Plot distribution of training data by label."""
    counts = np.bincount(labels_array)

    plt.figure(figsize=(8, 6))
    plt.bar(class_names, counts, color='purple')
    plt.xlabel('Class')
    plt.ylabel('Number of samples')
    plt.title('Distribution of training data by label')
    plt.xticks(rotation=45)
    plt.show()


# Model architecture functions
def adaptive_feature_recalibration(x, reduction_ratio=16):
    """Adaptive Feature Recalibration module."""
    channel = x.shape[-1]

    # Global context extraction
    gap = layers.GlobalAveragePooling2D()(x)
    gmp = layers.GlobalMaxPooling2D()(x)

    # Adaptive weight generation
    shared_dense1 = layers.Dense(channel // reduction_ratio, activation='relu')
    shared_dense2 = layers.Dense(channel, activation='sigmoid')

    gap_out = shared_dense2(shared_dense1(gap))
    gmp_out = shared_dense2(shared_dense1(gmp))

    # Adaptive fusion
    attention = layers.add([gap_out, gmp_out])
    attention = layers.Reshape((1, 1, channel))(attention)

    return layers.multiply([x, attention])


def progressive_feature_fusion_fixed(feature1, feature2):
    """Progressive Feature Fusion with channel and size alignment."""
    # Channel alignment: unify to the larger channel size
    channels1 = feature1.shape[-1]
    channels2 = feature2.shape[-1]
    target_channels = max(channels1, channels2)

    if channels1 != target_channels:
        feature1 = layers.Conv2D(target_channels, (1, 1), activation='relu')(feature1)
    if channels2 != target_channels:
        feature2 = layers.Conv2D(target_channels, (1, 1), activation='relu')(feature2)

    # Size alignment — upsample feature2 to feature1's size
    feature2_upsampled = layers.UpSampling2D(size=(2, 2))(feature2)

    # Adaptive weight generation
    combined = layers.add([feature1, feature2_upsampled])
    attention_weights = layers.GlobalAveragePooling2D()(combined)
    attention_weights = layers.Dense(target_channels, activation='sigmoid')(attention_weights)
    attention_weights = layers.Reshape((1, 1, target_channels))(attention_weights)

    # Weighted fusion
    fused = layers.multiply([combined, attention_weights])
    return fused


def create_afrn_model_fixed(input_shape, n_classes, resize_and_rescale=None, use_afr=True):
    """Create AFRN (Adaptive Feature Recalibration Network) model."""
    input_layer = Input(shape=input_shape)

    # Preprocessing
    x = resize_and_rescale(input_layer) if resize_and_rescale is not None else input_layer

    # Stage 1
    x1 = layers.Conv2D(32, (3, 3), activation='relu', padding='same')(x)
    x1 = layers.BatchNormalization()(x1)
    if use_afr:
        x1 = adaptive_feature_recalibration(x1)   # AFR enabled
    # w/o AFR: no recalibration, directly feed into downstream layers
    x1_pooled = layers.MaxPooling2D((2, 2))(x1)
    x1_pooled = layers.Dropout(0.2)(x1_pooled)

    # Stage 2
    x2 = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(x1_pooled)
    x2 = layers.BatchNormalization()(x2)
    if use_afr:
        x2 = adaptive_feature_recalibration(x2)   # AFR enabled
    x2_pooled = layers.MaxPooling2D((2, 2))(x2)
    x2_pooled = layers.Dropout(0.25)(x2_pooled)

    # Stage 3
    x3 = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(x2_pooled)
    x3 = layers.BatchNormalization()(x3)
    if use_afr:
        x3 = adaptive_feature_recalibration(x3)   # AFR enabled

    # Progressive feature fusion: fuse stage 2 and stage 3
    fused = progressive_feature_fusion_fixed(x2, x3)
    fused = layers.Dropout(0.3)(fused)

    # Classification head
    x = layers.GlobalAveragePooling2D()(fused)
    x = layers.Dense(64, activation='relu', kernel_regularizer=regularizers.l2(0.01))(x)
    x = layers.Dropout(0.4)(x)
    output = layers.Dense(n_classes, activation='softmax')(x)

    return models.Model(inputs=input_layer, outputs=output)


def create_data_augmentation():
    """Create data augmentation pipeline."""
    return tf.keras.Sequential([
        layers.RandomFlip("horizontal_and_vertical"),
        layers.RandomRotation(0.2),
    ])


def create_resize_rescale(image_size):
    """Create resize and rescale pipeline."""
    return tf.keras.Sequential([
        layers.Resizing(image_size, image_size),
        layers.Rescaling(1./255)
    ])


# Prediction functions
def predict(model, img, class_names):
    """Predict class and confidence for a single image."""
    img_array = tf.keras.preprocessing.image.img_to_array(img)
    img_array = tf.expand_dims(img_array, 0)

    predictions = model.predict(img_array)

    predicted_class = class_names[np.argmax(predictions[0])]
    confidence = round(100 * (np.max(predictions[0])), 2)
    return predicted_class, confidence


def predict_emotion(model, image, class_names):
    """Prediction function for Gradio interface."""
    # Convert image to OpenCV format
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    img = cv2.resize(image, (48, 48))
    img_input = np.expand_dims(img, axis=0)

    # Prediction
    pred = model.predict(img_input)
    predicted_class_idx = np.argmax(pred)
    confidence = round(np.max(pred) * 100, 2)
    predicted_class = class_names[predicted_class_idx]

    # Output string
    result = f"Predicted: {predicted_class}, Confidence: {confidence:.2f}%"
    return result


# Visualization functions
def plot_training_history(history, epochs):
    """Plot training and validation accuracy and loss."""
    acc = history.history['accuracy']
    val_acc = history.history['val_accuracy']
    loss = history.history['loss']
    val_loss = history.history['val_loss']

    plt.figure(figsize=(16, 8))
    plt.subplot(1, 2, 1)
    plt.plot(range(epochs), acc, label='Training Accuracy')
    plt.plot(range(epochs), val_acc, label='Validation Accuracy')
    plt.legend(loc='lower right')
    plt.title('Training and Validation Accuracy')

    plt.subplot(1, 2, 2)
    plt.plot(range(epochs), loss, label='Training Loss')
    plt.plot(range(epochs), val_loss, label='Validation Loss')
    plt.legend(loc='upper right')
    plt.title('Training and Validation Loss')
    plt.show()


def visualize_predictions(model, test_ds, class_names):
    """Visualize predictions on test samples."""
    plt.figure(figsize=(15, 15))
    for images, labels in test_ds.take(1):
        for i in range(9):
            ax = plt.subplot(3, 3, i + 1)
            plt.imshow(images[i].numpy().astype("uint8"))

            predicted_class, confidence = predict(model, images[i].numpy(), class_names)
            actual_class = class_names[labels[i]]

            plt.title(f"Actual: {actual_class},\n Predicted: {predicted_class}.\n Confidence: {confidence}%")
            plt.axis("off")


def plot_confusion_matrix(model, test_ds, class_names):
    """Generate and plot confusion matrix."""
    y_true = []
    y_pred = []

    for images, labels in test_ds:
        predictions = model.predict(images)
        predicted_labels = np.argmax(predictions, axis=1)

        y_true.extend(labels.numpy())
        y_pred.extend(predicted_labels)

    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)

    plt.figure(figsize=(100, 32))
    disp.plot(cmap=plt.cm.Blues)
    plt.title("Confusion Matrix")
    plt.xticks(rotation=45)
    plt.show()


def launch_gradio_interface(model, class_names):
    """Launch Gradio interface for emotion prediction."""
    interface = gr.Interface(
        fn=lambda image: predict_emotion(model, image, class_names),
        inputs=gr.Image(type="numpy", label="Upload a Face Image"),
        outputs=gr.Textbox(label="Prediction"),
        title="Facial Emotion Recognition",
        description="Upload a face image to see the predicted emotion and confidence score."
    )
    interface.launch()


def main():
    """Main execution function."""
    # Load dataset
    dataset = load_dataset(DATASET_PATH, IMAGE_SIZE, BATCH_SIZE)
    class_names = dataset.class_names
    print(f"Class names: {class_names}")

    # Inspect first batch
    for image_batch, labels_batch in dataset.take(1):
        print(f"Image batch shape: {image_batch.shape}")
        print(f"Labels batch: {labels_batch.numpy()}")

    # Prepare datasets
    train_ds, val_ds, test_ds = prepare_datasets(dataset)
    print(f"Training batches: {len(train_ds)}")
    print(f"Validation batches: {len(val_ds)}")
    print(f"Test batches: {len(test_ds)}")

    # Compute class weights
    class_weights_dict, labels_array = compute_class_weights(train_ds)
    print(f"Class weights: {class_weights_dict}")

    # Plot class distribution
    plot_class_distribution(class_names, labels_array)

    # Create data augmentation and apply to training data
    data_augmentation = create_data_augmentation()
    train_ds = train_ds.map(
        lambda x, y: (data_augmentation(x, training=True), y)
    ).prefetch(buffer_size=tf.data.AUTOTUNE)

    # Create model
    model = create_afrn_model_fixed((48, 48, 3), len(class_names), resize_and_rescale=None, use_afr=True)

    # Optimizer and callbacks
    optimizer = Adam(
        learning_rate=0.0001,
        beta_1=0.9,
        beta_2=0.999,
        epsilon=1e-8,
        clipnorm=1.0
    )

    callbacks = [
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.3,
            patience=3,
            min_lr=1e-8,
            verbose=1
        ),
        EarlyStopping(
            monitor='val_loss',
            patience=15,
            restore_best_weights=True,
            verbose=1
        )
    ]

    # Compile model
    model.compile(
        optimizer=optimizer,
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    # Print model summary
    model.summary()

    # Train model
    epochs = 200
    history = model.fit(
        train_ds,
        batch_size=BATCH_SIZE,
        validation_data=val_ds,
        verbose=1,
        epochs=epochs,
        class_weight=class_weights_dict,
        callbacks=callbacks
    )

    # Evaluate on test set
    scores = model.evaluate(test_ds)
    print(f"Test scores: {scores}")

    # Plot training history
    plot_training_history(history, epochs)

    # Test single prediction
    for images_batch, labels_batch in test_ds.take(1):
        first_image = images_batch[0].numpy().astype('uint8')
        first_label = labels_batch[0].numpy()

        print("First image to predict")
        plt.imshow(first_image)
        print(f"Actual label: {class_names[first_label]}")

        batch_prediction = model.predict(images_batch)
        print(f"Predicted label: {class_names[np.argmax(batch_prediction[0])]}")

    # Visualize predictions
    visualize_predictions(model, test_ds, class_names)

    # Single image prediction example (update path as needed)
    # img_path = ""
    # if os.path.exists(img_path):
    #     img = cv2.imread(str(img_path))
    #     img = cv2.resize(img, (48, 48))
    #     img_input = np.expand_dims(img, axis=0)
    #
    #     pred = model.predict(img_input)
    #     predicted_class_idx = np.argmax(pred)
    #     confidence = round(np.max(pred) * 100, 2)
    #     predicted_class = class_names[predicted_class_idx]
    #
    #     plt.imshow(img)
    #     plt.axis("off")
    #     plt.title(f"Predicted: {predicted_class}, Confidence: {confidence:.2f}")
    #     plt.show()

    # Plot confusion matrix
    plot_confusion_matrix(model, test_ds, class_names)

    # Save model
    model.save('Emotions.h5')
    print("Model saved as 'Emotions.h5'")

    # Launch Gradio interface (uncomment to use)
    # launch_gradio_interface(model, class_names)


if __name__ == "__main__":
    main()
