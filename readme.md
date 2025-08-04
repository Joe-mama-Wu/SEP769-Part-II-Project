# Fruit Image Classification using CNN and Transfer Learning and YOLO

This project implements three deep learning models for classifying images of fruits captured by a smart food scale. The two methods include a custom CNN built with the Keras Sequential API and a transfer learning approach based on MobileNetV2, and the most popular object detection model YOLOv8.

## Dataset

The dataset used in this project is from [Kaggle: Fruit Object Detection](https://www.kaggle.com/datasets/eunpyohong/fruit-object-detection). We applied preprocessing to filter out underrepresented classes and reorganized the images into training and test sets for classification tasks. 

To use the ipynb script dataset need to downloaad from the srouce website and  store into the folder "fruit"

Nine fruit classes are used:
- Apple
- Dragon Fruit
- Durian
- Grape
- Korean Melon
- Orange
- Pear
- Pineapple
- Watermelon

## Project Files

This repository contains three core Jupyter notebooks corresponding to three training pipelines:

- `YOLO-Training.ipynb`: Used to train an object detection model with YOLOv8.
- `Sequential-Kera.ipynb`: Implements a custom convolutional neural network (CNN) using the Keras Sequential API.
- `MobileNet-Training.ipynb`: Fine-tunes a pre-trained MobileNetV2 model for fruit image classification.

The trained models are saved as:

- `best.pt`: The trained YOLOv8 detection weights.
- `fruit_cnn_model.h5`: The trained weights of the custom CNN.
- `mobilenet_fruit_model.h5`: The trained weights of the MobileNetV2-based classifier.

Additionally, TFLite versions of the models are included for deployment on edge devices:

- `fruit_model.tflite`: TFLite version of the CNN.
- `mobilenet_fruit_model.tflite`: TFLite version of the MobileNetV2 classifier.



## Implementation Details

### Image Preprocessing and Normalization

- Images are resized to 128×128 for the CNN model and 224×224 for the MobileNetV2 model.
- For CNN, pixel values are scaled to [0, 1]. For MobileNetV2, values are normalized to [–1, 1].
- Both models use data augmentation: random zoom, shift, rotation, and horizontal flip.

### Grad-CAM

Grad-CAM was implemented for both models to highlight class-discriminative regions in the input image. The final convolutional layer was used to compute heatmaps, and the results were visualized using OpenCV overlays and matplotlib.



## Classification Performance

### CNN Model (Sequential Keras)

| Class         | Precision | Recall | F1-score | Support |
|---------------|-----------|--------|----------|---------|
| apple         | 0.89      | 0.89   | 0.89     | 482     |
| dragonfruit   | 0.91      | 0.87   | 0.89     | 319     |
| durian        | 0.85      | 0.99   | 0.91     | 535     |
| grape         | 0.94      | 0.96   | 0.95     | 216     |
| korean_melon  | 0.91      | 0.92   | 0.92     | 457     |
| orange        | 0.87      | 0.89   | 0.88     | 514     |
| pear          | 0.94      | 0.92   | 0.93     | 625     |
| pineapple     | 0.89      | 0.81   | 0.85     | 290     |
| watermelon    | 0.99      | 0.82   | 0.90     | 283     |
| **Accuracy**       |           |        | **0.90**  | 3721    |
| **Macro avg**      | 0.91      | 0.90   | 0.90     | 3721    |
| **Weighted avg**   | 0.91      | 0.90   | 0.90     | 3721    |

### MobileNetV2 (Transfer Learning)

| Class         | Precision | Recall | F1-score | Support |
|---------------|-----------|--------|----------|---------|
| apple         | 0.88      | 0.91   | 0.90     | 482     |
| dragonfruit   | 0.92      | 0.89   | 0.90     | 319     |
| durian        | 0.89      | 0.98   | 0.93     | 535     |
| grape         | 0.99      | 0.93   | 0.96     | 216     |
| korean_melon  | 0.92      | 0.92   | 0.92     | 457     |
| orange        | 0.88      | 0.90   | 0.89     | 514     |
| pear          | 0.95      | 0.91   | 0.93     | 625     |
| pineapple     | 0.88      | 0.87   | 0.87     | 290     |
| watermelon    | 0.97      | 0.87   | 0.92     | 283     |
| **Accuracy**       |           |        | **0.91**  | 3721    |
| **Macro avg**      | 0.92      | 0.91   | 0.91     | 3721    |
| **Weighted avg**   | 0.91      | 0.91   | 0.91     | 3721    |


## Application: Integration with Smart Food Scale

The purpose of training these three models goes beyond academic exploration — they are designed to be deployed in a **smart food scale system**. This system not only captures food images and classifies them using the trained CNN, MobileNetV2, or YOLOv8 models, but also integrates with a **real-time food weighing module** that we have developed separately.

By combining object classification with weight data, the system can compute **nutritional information**, estimate **serving sizes**, and provide **ingredient-level analysis**. All results are synchronized across platforms, including:

-  A mobile companion app for real-time tracking and history.
-  A web client for deeper nutritional insights and user dashboard access.

This pipeline lays the foundation for a comprehensive IoT-based dietary management solution, making it easier for users to monitor their food intake with minimal manual input.
