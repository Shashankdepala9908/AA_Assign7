import pandas as pd
from pathlib import Path

def load_kaggle_dataset(path: str = "data/Breast_cancer_data.csv"):
    """
    Loads the Kaggle dataset.
    Assumes last column is the target OR column named 'diagnosis'.
    """
    df = pd.read_csv(path)

    # Identify target column
    if "diagnosis" in df.columns:
        target_col = "diagnosis"
    else:
        target_col = df.columns[-1]

    X = df.drop(columns=[target_col])
    y = df[target_col]

    # Convert categorical target into numeric if needed
    if y.dtype == "object":
        y = y.astype("category").cat.codes

    return X, y

if __name__ == "__main__":
    X, y = load_kaggle_dataset()
    print("Shape:", X.shape)
    print("Target distribution:\n", y.value_counts())
