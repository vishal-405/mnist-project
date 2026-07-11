# Fashion MNIST Image Classifier

A neural network built with TensorFlow/Keras that classifies grayscale images of clothing into 10 categories. This project walks through the full workflow of an image classification pipeline — loading data, preprocessing, building a model, training, evaluating, and visualizing predictions.

## Overview

The Fashion MNIST dataset is a drop-in replacement for the classic MNIST digits dataset, except instead of handwritten digits, it contains images of clothing items. It's a common benchmark for testing image classification models because it's slightly more challenging than digit recognition while still being small and fast to train on.

This project builds a simple fully-connected (dense) neural network — no convolutional layers — to classify each image into one of 10 clothing categories.

## Dataset

- **Source**: `keras.datasets.fashion_mnist` (built into Keras, downloads automatically)
- **Training set**: 60,000 grayscale images, split into 55,000 for training and 5,000 for validation
- **Test set**: 10,000 grayscale images
- **Image size**: 28x28 pixels, single channel (grayscale)
- **Pixel values**: originally 0–255, scaled down to 0–1 by dividing by 255

### Classes
Each image belongs to one of the following 10 categories:

| Label | Class |
|-------|-------|
| 0 | T-shirt/top |
| 1 | Trouser |
| 2 | Pullover |
| 3 | Dress |
| 4 | Coat |
| 5 | Sandal |
| 6 | Shirt |
| 7 | Sneaker |
| 8 | Bag |
| 9 | Ankle boot |

## Data Preprocessing

1. The full training set (60,000 images) is split into:
   - A validation set of 5,000 images
   - A training set of the remaining 55,000 images
2. Pixel intensities are scaled from the 0–255 range down to 0–1 by dividing by 255, which helps the network train faster and more stably.
3. Labels are kept as integer class IDs (0–9) rather than one-hot encoded vectors, since the model uses sparse categorical crossentropy loss.

## Model Architecture

A simple sequential feedforward network:

```python
model = keras.models.Sequential()
model.add(keras.layers.Flatten(input_shape=[28, 28]))
model.add(keras.layers.Dense(300, activation="relu"))
model.add(keras.layers.Dense(100, activation="relu"))
model.add(keras.layers.Dense(10, activation="softmax"))
```

| Layer | Type | Output Shape | Activation |
|-------|------|--------------|------------|
| 1 | Flatten | 784 | — |
| 2 | Dense | 300 | ReLU |
| 3 | Dense | 100 | ReLU |
| 4 | Dense | 10 | Softmax |

- **Flatten**: converts each 28x28 image into a 1D vector of 784 pixel values.
- **Hidden layers**: two dense layers (300 and 100 neurons) with ReLU activation learn increasingly abstract representations of the input.
- **Output layer**: 10 neurons with softmax activation, producing a probability distribution over the 10 classes.

## Training Configuration

```python
model.compile(loss="sparse_categorical_crossentropy",
              optimizer="sgd",
              metrics=["accuracy"])

history = model.fit(X_train, y_train, epochs=30,
                     validation_data=(X_valid, y_valid))
```

- **Loss function**: Sparse categorical crossentropy (suited for integer-encoded class labels)
- **Optimizer**: Stochastic Gradient Descent (SGD)
- **Metric**: Accuracy
- **Epochs**: 30
- **Validation**: evaluated after each epoch on the 5,000-image validation set

Random seeds (`np.random.seed(42)`, `tf.random.set_seed(42)`) are set before building the model to keep results reproducible across runs.

## Evaluation

After training, the model is evaluated on the untouched 10,000-image test set using `model.evaluate(X_test, y_test)`, which reports final test loss and accuracy.

Training and validation accuracy/loss curves are plotted over the 30 epochs to check for overfitting or underfitting.

## Making Predictions

The notebook demonstrates inference on a handful of test images:

```python
X_new = X_test[:3]
y_pred = np.argmax(model.predict(X_new), axis=-1)
```

Since `model.predict()` returns probabilities for each class, `np.argmax` is used to pick the class with the highest probability. Predictions are then mapped back to human-readable class names and compared visually against the true labels using Matplotlib.

## Requirements

```
tensorflow
numpy
matplotlib
pandas
```

## Running the Project

Open the notebook in Jupyter, JupyterLab, or Google Colab and run the cells from top to bottom.

```bash
pip install tensorflow numpy matplotlib pandas
jupyter notebook mnist.ipynb
```

The dataset downloads automatically the first time you run it — no manual data setup required.

## Results

The model achieves strong test accuracy on the held-out test set after 30 epochs of training. Sample predictions on test images match the true labels, with predicted class names correctly matching the actual clothing items shown.

## Acknowledgments

Based on hands-on exercises from a neural networks course by Vizuara AI Labs.