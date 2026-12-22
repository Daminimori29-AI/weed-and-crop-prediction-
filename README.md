# AgriVision AI — See the plant. Understand the field.

**Live Demo:** https://sahuvanshika308-web.github.io/agrivision-ai/

AI & Data Science | Group Minor Project

AgriVision AI identifies crop and weed species from plant photos using a CNN model trained on the Plant Seedlings dataset (12 species, 5,538 images extracted: train 3,878 / validation 830 / test 830, CC BY-SA 4.0). It includes a fake/artificial-plant check before species identification, a plant library, analytics, Kisan Mitra voice assistant (Hindi/English/Hinglish) and Easy Mode for low-literacy users. The demo runs in the browser, no login needed.

Note: predictions can be wrong for plants outside the 12 trained species or photos very different from training data.

# 🌱 AI-Based Crop and Weed Species Detection

An AI-powered plant identification application that uses Deep Learning and Convolutional Neural Networks (CNN) to identify selected crop and weed species from images.

The application provides an image-upload option and a live-camera option. It first checks whether the submitted image is likely to contain a plant. If the image passes this check, the species model predicts the plant class and displays the crop/weed category, confidence score, and relevant agricultural guidance.

## Features

- **12-species identification** using a CNN-based model.
- **Crop and weed classification** based on the predicted species.
- **Image upload** from a device.
- **Live camera capture** through the Streamlit interface.
- **Non-plant image screening** using a separate binary validation model.
- **Confidence score** for the predicted species.
- **Prediction score breakdown** for all 12 classes.
- **Agricultural guidance**, including general precautions and weed-control information.
- **Herbicide safety information** and a usage disclaimer.
- **Streamlit web interface** with a simple, user-friendly layout.

## Supported Species

### Crops
1. Common wheat
2. Maize
3. Sugar beet

### Weeds
1. Black-grass
2. Charlock
3. Cleavers
4. Common Chickweed
5. Fat Hen
6. Loose Silky-bent
7. Scentless Mayweed
8. Shepherd's Purse
9. Small-flowered Cranesbill

## Dataset

The species-classification model is based on the **Plant Seedlings Dataset V2**, containing images from 12 plant classes.

Dataset source: [Plant Seedlings Dataset V2 on Kaggle](https://www.kaggle.com/datasets/vbookshelf/v2-plant-seedlings-dataset)

The species dataset is divided into training and validation subsets during model training. A separate validation dataset is used to train the plant/non-plant screening model.

> Note: The non-plant screening model is an initial filter, not a guarantee that every possible non-plant image will be rejected. Model predictions can also be incorrect, especially for visually similar species or images that differ from the training data.

## Technologies Used

- Python
- TensorFlow and Keras
- Convolutional Neural Network (CNN)
- Streamlit
- NumPy
- Pillow (PIL)

## Project Files

Keep the following files and folders in the same project directory:

```text
project-folder/
├── app.py
├── weed_info.py
├── species_model.keras
├── species_class_names.json
├── validation_model.keras
├── validation_class_names.json
├── dataset/
├── validation_dataset/
└── README.md
```

The application requires `weed_info.py` and both trained model files (`species_model.keras` and `validation_model.keras`) to run. The class-name JSON files should also be kept with the models.

## Installation

1. Install Python (the project was tested with Python 3.12).
2. Open a terminal in the project directory.
3. Install the required packages:

```bash
pip install streamlit tensorflow numpy pillow
```

## Run the Application

From the project directory, run:

```bash
py -3.12 -m streamlit run app.py
```

Streamlit will provide a local address in the terminal. Open that address in a browser to use the application.

## How to Use

1. Open the application.
2. Choose **Upload Image** or **Live Camera**.
3. Upload or capture a clear image of a single plant.
4. Select the identification button.
5. View the predicted species, crop/weed category, confidence score, and available guidance.
6. If the submitted image is not recognized as a plant, the application displays a message asking for another image.

For better results, use a clear, well-lit image in which the plant is visible and occupies a reasonable part of the frame.

## Limitations and Future Improvements

- The model currently supports only the 12 species listed above.
- Similar-looking plants may be confused by the model.
- Prediction confidence is not a guarantee of correctness.
- The plant/non-plant screening model may not reject every unrelated image.
- Detailed species-specific guidance is not available for every supported weed; general guidance may be shown where detailed information is unavailable.

Possible future improvements include:
- Expanding the dataset with accurately labelled images.
- Improving model accuracy and testing on more real-world images.
- Adding more crop and weed species.
- Adding more verified species-specific agricultural information.
- Optimizing the application for mobile devices.

## Disclaimer

This application is intended to provide informational support for plant identification and learning. It should not be used as the sole basis for pesticide selection, herbicide application, or other agricultural decisions. Always verify the identification and follow local agricultural guidance and product-label instructions before taking action.

## Dataset Information

This project uses separate datasets for plant species classification and plant/non-plant image validation.

### 1. Plant Species Dataset

- Dataset: Plant Seedlings Dataset V2
- Contains images belonging to 12 plant species.
- Includes 3 crop classes and 9 weed classes.
- Used to train the species classification model.

### 2. Plant and Non-Plant Validation Dataset

This dataset is used to distinguish plant images from non-plant images.

- Plant images are organized into species folders.
- Non-plant images are obtained using the CIFAR-10 dataset.
- Used to train the validation model.

### 3. Dataset Availability

The complete datasets are not included in this GitHub repository because of their large storage requirements (approximately 3.25 GB combined).

Users who want to retrain the models must download and prepare the datasets separately.

### 4. Required Dataset Structure

```text
project/
│
├── dataset/
│   ├── Black-grass/
│   ├── Charlock/
│   ├── Cleavers/
│   ├── Common Chickweed/
│   ├── Common wheat/
│   ├── Fat Hen/
│   ├── Loose Silky-bent/
│   ├── Maize/
│   ├── Scentless Mayweed/
│   ├── Shepherd's Purse/
│   ├── Small-flowered Cranesbill/
│   └── Sugar beet/
│
├── validation_dataset/
│   ├── plant/
│   └── non_plant/
```

### 5. Model Training

After preparing the required datasets, run the following commands:

Train the species classification model:

```bash
python train_species.py
```

Train the plant/non-plant validation model:

```bash
python train_validation.py
```

The trained models are saved as `.keras` files.

**Note:** Pre-trained models are already included in this repository. Therefore, users can run the application without downloading the training datasets or retraining the models.
