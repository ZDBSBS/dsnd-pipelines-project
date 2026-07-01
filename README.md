# Data Science Pipeline Project

This project builds a machine learning pipeline to predict whether a customer recommends a clothing product based on review data.

The dataset contains numerical, categorical, and text features from customer reviews. The final model pipeline preprocesses these different feature types, creates text-based features using TF-IDF, trains a classification model, tunes hyperparameters with cross-validation, and evaluates the final model on a held-out test set.

## Project Overview

The goal of this project is to create a complete machine learning pipeline for a binary classification task.

The target variable is:

- `Recommended IND`
  - `1`: the customer recommends the product
  - `0`: the customer does not recommend the product

The model uses the following types of input data:

- Numerical features:
  - `Age`
  - `Positive Feedback Count`

- Categorical features:
  - `Clothing ID`
  - `Division Name`
  - `Department Name`
  - `Class Name`

- Text features:
  - `Title`
  - `Review Text`

The text columns are combined inside the pipeline and transformed into numerical features using TF-IDF vectorization.

## Repository Structure

```text
dsnd-pipelines-project
├── starter
│   ├── data
│   │   └── reviews.csv
│   ├── README.md
│   └── starter.ipynb
├── README.md
├── requirements.txt
├── LICENSE.txt
├── CODEOWNERS
└── .gitignore
```

## Files

- `starter/starter.ipynb`  
  Main Jupyter Notebook containing the full project workflow, including data exploration, pipeline creation, model training, hyperparameter tuning, and final evaluation.

- `starter/data/reviews.csv`  
  Dataset used for training and evaluating the machine learning pipeline.

- `requirements.txt`  
  Python dependencies required to run the project.

- `README.md`  
  Project documentation and setup instructions.

- `LICENSE.txt`  
  License information for the project.

## Getting Started

To run this project locally, clone the repository and create a virtual environment.

```bash
git clone https://github.com/ZDBSBS/dsnd-pipelines-project.git
cd dsnd-pipelines-project
```

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/Scripts/activate
```

Install the required dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If needed, install additional notebook support:

```bash
python -m pip install ipykernel
python -m ipykernel install --user --name dsnd-pipelines-project --display-name "Python (.venv dsnd-pipelines-project)"
```

## Dependencies

The project uses the following main Python packages:

- `pandas`
- `numpy`
- `scikit-learn`
- `spacy`
- `jupyter`
- `ipykernel`

The model pipeline also uses several scikit-learn components, including:

- `Pipeline`
- `ColumnTransformer`
- `StandardScaler`
- `OneHotEncoder`
- `TfidfVectorizer`
- `FunctionTransformer`
- `LogisticRegression`
- `GridSearchCV`

## Project Workflow

The notebook follows these main steps:

1. Load and inspect the dataset.
2. Separate features and target labels.
3. Check target class distribution.
4. Split the data into training and test sets.
5. Define numerical, categorical, and text feature groups.
6. Build preprocessing steps for each feature type.
7. Combine text columns inside the pipeline.
8. Convert text data into TF-IDF features.
9. Train a baseline logistic regression model.
10. Evaluate the baseline model using accuracy, precision, recall, F1-score, and a confusion matrix.
11. Fine-tune the pipeline using `GridSearchCV`.
12. Evaluate the tuned model on the test set.

## Model Pipeline

The final machine learning pipeline includes:

- Numerical preprocessing with `StandardScaler`
- Categorical preprocessing with `OneHotEncoder`
- Text feature creation using a custom `FunctionTransformer`
- Text vectorization using `TfidfVectorizer`
- Classification using `LogisticRegression`

All preprocessing and prediction steps are included inside the pipeline.

## Model Evaluation

The baseline model achieved an accuracy of approximately `86.8%` on the test set.

The tuned model achieved an accuracy of approximately `86.8%` on the test set.

Because the dataset is imbalanced, the model is evaluated not only with accuracy, but also with:

- Precision
- Recall
- F1-score
- Confusion matrix

The tuned model was selected using `GridSearchCV` with 3-fold cross-validation and weighted F1-score as the scoring metric.

## How to Run the Notebook

Open the notebook in VS Code or Jupyter Notebook:

```text
starter/starter.ipynb
```

Select the virtual environment kernel:

```text
Python (.venv dsnd-pipelines-project)
```

Then run all cells from top to bottom.

## License

See [LICENSE.txt](LICENSE.txt).