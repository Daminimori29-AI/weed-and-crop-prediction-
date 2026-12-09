
import tensorflow as tf
import os
import random
import json

# Dataset paths
PLANT_DIR = "validation_dataset/plant"
NON_PLANT_DIR = "validation_dataset/non_plant"

IMG_SIZE = (64, 64)
BATCH_SIZE = 32
EPOCHS = 12

# Supported image formats
extensions = (".jpg", ".jpeg", ".png", ".bmp")

# Collect image paths
plant_images = [
    os.path.join(root, file)
    for root, dirs, files in os.walk(PLANT_DIR)
    for file in files
    if file.lower().endswith(extensions)
]

non_plant_images = [
    os.path.join(root, file)
    for root, dirs, files in os.walk(NON_PLANT_DIR)
    for file in files
    if file.lower().endswith(extensions)
]

print("Plant images:", len(plant_images))
print("Non-plant images:", len(non_plant_images))

# Balance both categories
random.seed(42)
count = min(len(plant_images), len(non_plant_images))

random.shuffle(plant_images)
random.shuffle(non_plant_images)

plant_images = plant_images[:count]
non_plant_images = non_plant_images[:count]

# Split into training and validation data
split = int(count * 0.8)

train_paths = plant_images[:split] + non_plant_images[:split]
train_labels = [1] * split + [0] * split

val_paths = plant_images[split:] + non_plant_images[split:]
val_labels = [1] * (count - split) + [0] * (count - split)

# Shuffle data
train_data = list(zip(train_paths, train_labels))
val_data = list(zip(val_paths, val_labels))

random.shuffle(train_data)
random.shuffle(val_data)

train_paths, train_labels = zip(*train_data)
val_paths, val_labels = zip(*val_data)

# Load and preprocess images
def load_image(path, label):
    image = tf.io.read_file(path)
    image = tf.io.decode_image(
        image, channels=3, expand_animations=False
    )
    image.set_shape([None, None, 3])
    image = tf.image.resize(image, IMG_SIZE)
    return image, tf.cast(label, tf.float32)

def create_dataset(paths, labels, training=False):
    dataset = tf.data.Dataset.from_tensor_slices((list(paths), list(labels)))
    dataset = dataset.map(load_image, num_parallel_calls=tf.data.AUTOTUNE)

    if training:
        dataset = dataset.shuffle(1000)

    return dataset.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

train_ds = create_dataset(train_paths, train_labels, True)
val_ds = create_dataset(val_paths, val_labels)

# Build binary classification model
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(64, 64, 3)),
    tf.keras.layers.Rescaling(1./255),

    tf.keras.layers.Conv2D(32, 3, activation="relu"),
    tf.keras.layers.MaxPooling2D(),

    tf.keras.layers.Conv2D(64, 3, activation="relu"),
    tf.keras.layers.MaxPooling2D(),

    tf.keras.layers.Conv2D(128, 3, activation="relu"),
    tf.keras.layers.MaxPooling2D(),

    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(128, activation="relu"),
    tf.keras.layers.Dropout(0.4),
    tf.keras.layers.Dense(1, activation="sigmoid")
])

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

# Train model
model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS
)

# Save model
model.save("validation_model.keras")

with open("validation_class_names.json", "w") as file:
    json.dump(["non_plant", "plant"], file)

print("Training completed successfully!")
print("Validation model saved!")
