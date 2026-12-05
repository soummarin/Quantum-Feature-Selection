"""Dataset loading and stratified splitting (Breast Cancer Wisconsin Diagnostic)."""
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

DATASET_INFO = {
    "name": "Breast Cancer Wisconsin (Diagnostic) - WDBC",
    "source": "UCI ML Repository; bundled with scikit-learn (no download needed)",
    "url": "https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic",
    "license": "CC BY 4.0 (as stated on the UCI repository page)",
    "samples": 569,
    "features": 30,
    "classes": "malignant (212) / benign (357)",
}


def load_data():
    """Return (X, y). y = 1 for MALIGNANT, 0 for benign.

    scikit-learn encodes malignant=0; we flip it so the clinically important
    class is the positive class for precision / recall / F1 / ROC-AUC.
    """
    ds = load_breast_cancer(as_frame=True)
    X = ds.data.copy()
    y = (1 - ds.target).astype(int).rename("malignant")
    return X, y


def stratified_split(X, y, test_size=0.2, seed=42):
    """Stratified train/test split. The test set is never used for any decision."""
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=seed)
