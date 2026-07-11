# Hands-On Neural Networks: Classification & Regression

A small collection of neural network experiments built with TensorFlow/Keras, covering both a classification task and a regression task. Put together while working through the fundamentals of building, training, and evaluating neural nets from scratch.

## What's inside

### Project 1: Fashion MNIST Classifier
A multi-layer neural network that classifies grayscale images of clothing items (t-shirts, trousers, sneakers, bags, etc.) into 10 categories.

- Dataset: Fashion MNIST (60,000 training images, 10,000 test images, 28x28 pixels)
- Model: Simple feedforward network — `Flatten -> Dense(300, relu) -> Dense(100, relu) -> Dense(10, softmax)`
- Loss: Sparse categorical crossentropy, optimized with SGD
- Trained for 30 epochs, with accuracy and loss tracked on a held-out validation set

### Project 2: California Housing Price Predictor
A regression model that predicts median house values for California districts based on features like income, location, and population.

- Dataset: California Housing dataset (via `sklearn.datasets`)
- Model: `Dense(30, relu) -> Dense(1)`
- Loss: Mean squared error, optimized with SGD
- Trained for 20 epochs, evaluated against a test set with predicted vs. actual value comparisons

## Getting Started

### Requirements
```
tensorflow
scikit-learn
numpy
pandas
matplotlib
```

### Running it
Open `mnist.ipynb` in Jupyter Notebook, Google Colab, or JupyterLab and run the cells in order. Both projects are self-contained within the notebook — the classification project runs first, followed by the regression project.

```bash
pip install tensorflow scikit-learn numpy pandas matplotlib
jupyter notebook mnist.ipynb
```

## Notes
- Random seeds are set (`np.random.seed(42)`, `tf.random.set_seed(42)`) before training for reproducibility.
- The Fashion MNIST model achieves strong classification accuracy on the test set, with correct predictions visualized against sample images.
- The housing regression model's predictions are compared directly against actual values at the end of the notebook to sanity-check performance.

## Acknowledgments
Based on hands-on exercises from a neural networks course by Vizuara AI Labs.