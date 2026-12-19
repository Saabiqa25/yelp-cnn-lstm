# Yelp review sentiment with CNN and LSTM

Built, tuned and compared CNN and LSTM classifiers on about 598,000 Yelp reviews, reaching about 94.5% test accuracy.

![Baseline vs optimised CNN](figures/cnn-baseline-vs-tuned.png)

## Problem

Businesses receive more reviews than anyone can read. The task was to compare two deep-learning architectures for positive/negative classification and measure what hyperparameter optimisation adds.

## Approach

- **Data:** [Yelp Review Polarity](https://www.tensorflow.org/datasets/catalog/yelp_polarity_reviews) (560,000 train, 38,000 test), loaded with TensorFlow Datasets.
- **Preprocessing:** cleaning, tokenisation and padding (`01_eda.ipynb`).
- **Models:** a baseline and a Keras Tuner-optimised CNN (`02_cnn.ipynb`), and baseline and deeper LSTM models (`03_lstm.ipynb`, `04_lstm_deep.ipynb`), all with early stopping.
- **Evaluation:** accuracy, precision, recall, F1, ROC-AUC and PR-AUC.

## Results

| Model | Metric | Value |
|---|---|---|
| Tuned CNN | Validation / test accuracy | 94.9% / 94.5% |
| Tuned CNN | ROC-AUC | 0.987 |
| Deep LSTM | Accuracy / F1 / ROC-AUC | 94.7% / 94.68% / 0.9885 |

![Deep LSTM training curves and test confusion matrix](figures/lstm-curves-confusion.png)

## How to run

The notebooks were run on Google Colab with a GPU. Open them in Colab (or Jupyter with a GPU), install the requirements, and run top to bottom; the dataset downloads automatically through TensorFlow Datasets. Remove the Google Drive mount cell if you are not saving checkpoints to Drive.

```bash
pip install -r requirements.txt
```

## My role

Sole author: preprocessing, both architectures, tuning and evaluation.
