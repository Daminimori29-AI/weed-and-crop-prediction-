import tensorflow as tf
import os
from PIL import Image

# Dataset download
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()

# Non-plant folder
save_path = "validation_dataset/non_plant"

os.makedirs(save_path, exist_ok=True)

# CIFAR-10 classes
classes = [
    "airplane", "automobile", "bird", "cat",
    "deer", "dog", "frog", "horse", "ship", "truck"
]

count = 0

for images, labels in [(x_train, y_train), (x_test, y_test)]:

    for image, label in zip(images, labels):

        class_name = classes[int(label[0])]

        class_folder = os.path.join(save_path, class_name)

        os.makedirs(class_folder, exist_ok=True)

        img = Image.fromarray(image)

        img.save(os.path.join(class_folder, f"{count}.jpg"))

        count += 1

print("Non-plant dataset downloaded successfully!")
print("Total images:", count)