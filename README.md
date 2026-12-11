# Wine Quality Prediction Using Machine Learning

## Project Overview

This project explores the application of machine learning to predict wine quality ratings based on physicochemical properties. Multiple supervised learning algorithms and ensemble learning techniques are implemented, evaluated, and optimized to identify the most effective approach for predicting wine quality.

The project follows an end-to-end data science workflow, beginning with exploratory data analysis and preprocessing, followed by model training, performance evaluation, hyperparameter optimization, and final model selection.

---

## Project Objectives

- Analyze feature distributions, correlations, and class imbalance.
- Implement and compare supervised machine learning algorithms.
- Investigate the effectiveness of ensemble learning techniques.
- Evaluate model performance, stability, and generalization.
- Optimize model hyperparameters through Grid Search and Randomized Search.
- Select the best-performing model using Quadratic Weighted Kappa (QWK).

---

## Machine Learning Models

### Baseline Models

- Dummy Classifier
- K-Nearest Neighbors (KNN)
- Decision Tree
- Logistic Regression
- Linear Regression
- Perceptron

### Ensemble Models

- Manual Majority Voting
- Bagging Classifier
- Random Forest
- AdaBoost
- Gradient Boosting
- Hard Voting
- Soft Voting
- Weighted Soft Voting

---

## Project Workflow

| Stage | Description |
|:-----:|-------------|
| 1 | Data Loading and Inspection |
| 2 | Exploratory Data Analysis (EDA) |
| 3 | Feature and Target Preparation |
| 4 | Data Preprocessing and Pipeline Construction |
| 5 | Baseline Machine Learning Models |
| 6 | Ensemble Learning |
| 7 | Cross-Validation and Model Evaluation |
| 8 | Hyperparameter Tuning and Final Model Selection |

---

## Evaluation Metrics

| Metric | Description |
|--------|-------------|
| Accuracy | Proportion of correctly classified observations. |
| Quadratic Weighted Kappa (QWK) | Measures agreement between actual and predicted ordinal ratings while penalizing larger prediction errors. |
| Root Mean Squared Error (RMSE) | Measures prediction error magnitude with greater penalties for larger errors. |
| Mean Absolute Error (MAE) | Measures the average absolute difference between actual and predicted ratings. |
| Macro F1-Score | Evaluates classification performance while assigning equal importance to each class. |
| ROC-AUC | Evaluates the ability of a classifier to distinguish between classes. |
| Average Precision (AP) | Summarizes precision-recall performance across classification thresholds. |
| Class-Specific Recall | Measures the proportion of correctly identified observations within each class. |
| Within-One-Grade Accuracy | Measures the proportion of predictions within one quality rating of the actual value. |

**Quadratic Weighted Kappa (QWK)** serves as the primary evaluation metric because wine quality ratings are ordinal, allowing larger prediction errors to receive greater penalties.

---

## Experimental Methodology

- Stratified 80/20 training and validation split.
- Feature standardization using `StandardScaler`.
- Reusable machine learning pipelines to prevent preprocessing-related data leakage.
- Stratified five-fold cross-validation.
- One-vs-Rest multiclass ROC-AUC analysis.
- Micro, Macro, and Weighted performance averaging.
- Precision-Recall and minority-class performance analysis.
- Hyperparameter optimization using `GridSearchCV` and `RandomizedSearchCV`.
- Reproducible experiments using a fixed random state of `42`.

---

## Technologies and Libraries

| Technology | Purpose |
|------------|---------|
| Python | Primary programming language |
| Jupyter Notebook | Interactive development and experimental analysis |
| NumPy | Numerical computation |
| Pandas | Data manipulation and analysis |
| Scikit-learn | Machine learning and statistical evaluation |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Pathlib | Cross-platform file path management |

---

## Installation and Setup

### Prerequisites

- Python 3
- Jupyter Notebook or Visual Studio Code
- Conda or another Python environment manager (optional)

### Install Dependencies

```bash
pip install numpy pandas scikit-learn matplotlib seaborn jupyter
```

Alternatively, using Conda:

```bash
conda create -n winegrade python
conda activate winegrade
conda install numpy pandas scikit-learn matplotlib seaborn jupyter
```

### Dataset Configuration

Ensure that `train.csv` is located within the `wine data/` directory relative to the notebook.

```text
WineGrade/
├── README.md
├── src.ipynb
└── wine data/
    └── train.csv
```

### Running the Project

Launch Jupyter Notebook from the project directory:

```bash
jupyter notebook
```

Open `src.ipynb` and execute all cells sequentially from Stage 1 through Stage 8.

The notebook can also be executed using Visual Studio Code with the Python and Jupyter extensions installed.

---

## Project Limitations

- Class imbalance may affect prediction performance for minority wine quality ratings.
- The validation dataset was examined during model development.
- Hyperparameter optimization uses non-nested cross-validation.
- Improved performance in one evaluation metric does not necessarily indicate improvement across all metrics.
- Predicted class probabilities have not been calibrated.
- Additional independent datasets are required to establish broader model generalization.

---

## Future Improvements

- Investigate ordinal classification algorithms.
- Explore additional feature engineering techniques.
- Implement class imbalance mitigation strategies.
- Investigate probability calibration.
- Implement nested cross-validation.
- Explore additional boosting algorithms.
- Evaluate model performance using independent external datasets.

---
