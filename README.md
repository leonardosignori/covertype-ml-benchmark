# covertype-ml-benchmark
# Forest Cover Type Classification — ML & Neural Networks Benchmark

A comparative study of classical Machine Learning algorithms and Deep Learning models on the **Covertype** dataset. The project trains, evaluates and benchmarks several classifiers on both the *raw* and a *pre-processed* (rescaled + SMOTE-balanced) version of the dataset, measuring accuracy, F1 score, recall, training time and memory footprint.

## Dataset

The project uses the [Forest Covertype dataset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_covtype.html) provided by `sklearn.datasets.fetch_covtype`. It contains **581,012 samples** described by **54 features** (10 continuous cartographic variables + 44 binary variables for wilderness areas and soil types) and labelled with **7 forest cover classes**. The dataset is strongly imbalanced, which motivates the use of SMOTE.

## Project structure

```
codice/
├── main.py            # Main pipeline: loads data, preprocesses, trains, evaluates, plots
├── MLfunctions.py     # Helpers for classical ML: PCA, training/eval, parametric analysis
├── NNfunctions.py     # Neural network architectures (DNN, CNN, Autoencoder) + training
└── plots.py           # Plotting utilities (histograms, confusion matrix, benchmarks, …)
```

You will also need two output directories at the project root for the model-saving code paths to work:

```
MLmodels/    # populated with saved sklearn models
NNmodels/    # populated with saved Keras models (.h5)
```

## Requirements

The project is written in Python 3 and relies on the following libraries:

- `numpy`, `pandas`
- `scikit-learn`
- `imbalanced-learn` (for SMOTE)
- `tensorflow` / `keras`
- `matplotlib`, `seaborn`

Install everything with:

```bash
pip install numpy pandas scikit-learn imbalanced-learn tensorflow matplotlib seaborn
```

## How to run

From the project folder, simply run:

```bash
python main.py
```

The whole pipeline (data loading → preprocessing → training of every model → evaluation → plots) is executed in sequence. Results are appended to a `results.txt` file in the working directory and plots are shown interactively via `matplotlib`.

## Pipeline overview

### 1. Data loading and exploration
- The full Covertype dataset is fetched from scikit-learn.
- Samples are randomly shuffled (the script currently keeps 100% of the data; the ratio can be reduced — e.g. to 0.01 — to experiment with 1% of the data for faster iterations).
- Histograms of the first 10 continuous features are plotted.

### 2. Pre-processing
- **Train/test split** (80% / 20%) via `train_test_split`.
- **Class distribution** of the training set is plotted as a pie chart.
- **Feature rescaling**: the first 10 continuous features are standardised with `StandardScaler`; the binary features are left untouched. The scaler is fit on the training set only and then applied to both sets.
- **Class balancing**: `SMOTE` is used to oversample minority classes in the training set. The resulting class distribution is plotted again.
- **Optional PCA**: `pca_transform` can apply PCA to both datasets (toggle via the `pca_option` argument: `'yes'` or `'no'`). When enabled, the cumulative explained-variance plot is shown to help choose the number of components.

This produces two parallel pipelines that are evaluated side-by-side throughout the rest of the script:
- **Raw**: original split, no rescaling, no balancing.
- **Balanced**: rescaled + SMOTE-balanced.

### 3. Classical Machine Learning models

Three classifiers are trained on both the raw and the balanced datasets:

| Model           | Library       | Hyperparameters used     |
|-----------------|--------------|--------------------------|
| Bagging         | `sklearn`    | `n_estimators=30`        |
| Decision Tree   | `sklearn`    | `max_depth=35`           |
| K-Nearest Neighbors | `sklearn` | `n_neighbors=3`         |

For each classifier the script:
- Trains and evaluates the model via `train_and_evaluate_classifier`, which records training time (`time.time`) and memory usage (`tracemalloc`).
- Saves the metrics to `results.txt`.
- Plots a confusion matrix.

A `parametric_analysis` helper is also provided (commented out by default) to scan a range of hyperparameter values and plot test/train accuracy and training time, useful to spot under/overfitting and pick a good operating point.

An `evaluate_overfitting` helper performs **K-Fold cross-validation** (default `n_splits=4`) and prints mean and standard deviation of the accuracy scores.

### 4. Neural Network models

After classical ML, the labels are one-hot encoded with `OneHotEncoder` and three neural architectures are trained:

#### Dense Neural Network (DNN)
A fully-connected network with 4 hidden Dense layers (512 → 256 → 64 → 32, ReLU activations) each followed by `Dropout(0.2)` and `BatchNormalization`, and a final `softmax` layer with 7 outputs. Trained on both the raw and the balanced dataset.

#### "Convolutional" Neural Network (CNN)
The 1D feature vector is first compressed through two Dense layers, then **reshaped to a 16×16×1 tensor** and passed through a Conv2D + MaxPooling block, before being flattened and fed into a small Dense head. Trained only on the balanced dataset.

#### Autoencoder + DNN
An undercomplete `autoencoder_model` reduces the input dimensionality (default `encoding_dim=64`). The encoder is then detached and used to feed a fresh DNN classifier (`train_and_evaluate_nn_with_autoencoder`). This explores whether a learned compressed representation helps classification.

All neural networks are compiled with **Adam** optimiser and **categorical cross-entropy** loss, trained for 15 epochs (80 for the raw-dataset DNN with a larger batch size) and evaluated with the same metrics as the classical models (accuracy, F1, recall, time, memory). Training history is plotted (accuracy and loss vs. epoch).

### 5. Benchmark plots

At the end of the classical-ML block, the script produces grouped bar plots comparing Accuracy, F1, Recall and computational time across KNN, Decision Tree and Bagging — for both the raw and the balanced pipelines — via `bar_classifiers_benckmarks`.

## Outputs

Running the script produces:

- `results.txt` — appended log with all metrics for every model/dataset combination.
- Saved models in `MLmodels/` (sklearn) and `NNmodels/` (Keras `.h5`).
- A series of `matplotlib` figures shown interactively: feature histograms, class distribution pie charts, PCA variance curve (if enabled), confusion matrices, training history plots and the final benchmark bar plots.

## Notes and known caveats

- The script saves classical ML models with `classifier.save(...)`, but scikit-learn estimators do not implement a `.save()` method — use `joblib.dump`/`pickle` instead if you need persistence to work out of the box.
- `parametric_analysis` expects `train_and_evaluate_classifier` to return an extra `accuracy_train` value (see the comment in the code). To use it, add `accuracy_train` to the return tuple.
- The folders `MLmodels/` and `NNmodels/` must exist before running with `save_model=True`.
- Several comments inside the source files are in Italian; the logic is documented above.
- Running on the full dataset can be slow and memory-intensive, especially for KNN. Reduce the sampling ratio in `main.py` for faster experimentation.

## License

Add your preferred license here (e.g. MIT, Apache 2.0, …).
