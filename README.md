# Plant Leaf Disease Detection using Machine Learning

## Overview
This project implements a Convolutional Neural Network (CNN) based system for detecting diseases in plant leaves. The model is trained to classify images of plant leaves into various disease categories and healthy states for three types of plants: Pepper Bell, Potato, and Tomato. Additionally, a Flask web application is provided for easy image upload and real-time prediction.

## Features
- **CNN Model**: A deep learning model trained on a dataset of plant leaf images.
- **Disease Classification**: Supports classification into 9 categories:
  - Pepper bell Bacterial spot
  - Pepper bell healthy
  - Potato Early blight
  - Potato Late blight
  - Potato healthy
  - Tomato Bacterial spot
  - Tomato Early blight
  - Tomato Late blight
  - Tomato healthy
- **Web Interface**: User-friendly Flask web app for uploading images and viewing predictions.
- **Evaluation Metrics**: Includes training history, confusion matrices, and performance reports.

## Installation

### Prerequisites
- Python 3.7 or higher
- TensorFlow 2.x
- Flask

### Steps
1. Clone the repository:
   ```
   git clone https://github.com/your-username/Plant-Leaf-Disease-Detection-Using-Machine-Learning.git
   ```

2. Install the required packages:
   ```
   pip install tensorflow flask werkzeug numpy matplotlib seaborn scikit-learn
   ```

3. Ensure the dataset is in the correct directory structure (see Dataset section).

4. Run the training script (optional, if you want to retrain the model):
   - Open `cnn_train.ipynb` in Jupyter Notebook and execute the cells.

5. Start the Flask app:
   ```
   python app.py
   ```
   The app will run on `http://localhost:5000`.

## Usage

### Training the Model
- Use the `cnn_train.ipynb` notebook to train the CNN model.
- The notebook includes data preprocessing, model architecture, training, evaluation, and visualization of results.
- Trained model is saved as `plant_leaf_disease_cnn_model.keras`.

### Web Application
- Upload a plant leaf image (PNG, JPG, JPEG) via the web interface.
- The model will predict the disease class and display the result.

### API Endpoint
- POST to `/predict` with a file upload to get JSON response with the predicted class.

## Model Details
- **Architecture**: Sequential CNN with Conv2D, BatchNormalization, MaxPooling, Flatten, Dense layers.
- **Input Size**: 128x128 RGB images.
- **Optimizer**: Adam with learning rate 0.0001.
- **Loss Function**: Categorical Crossentropy.
- **Epochs**: 30.
- **Data Augmentation**: Includes horizontal flip, zoom, shear, rotation, and shifts for training robustness.

## Dataset
- The dataset is organized into `train`, `val`, and `test` directories under `plant_dataset`.
- Each subdirectory contains folders for each class.
- Source: PlantVillage dataset (subset).
- Ensure the paths in the code match your local setup (e.g., `D:\project\plant_dataset` in the notebook).

## Technologies Used
- **Python**: Core language.
- **TensorFlow/Keras**: For building and training the CNN model.
- **Flask**: Web framework for the application.
- **Matplotlib/Seaborn**: For visualizations.
- **Scikit-learn**: For evaluation metrics.



