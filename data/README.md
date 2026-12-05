# Data

Q-Select uses the **Breast Cancer Wisconsin (Diagnostic)** dataset (WDBC), loaded with
`sklearn.datasets.load_breast_cancer`. **No file needs to be downloaded or stored here.**

* 569 samples, 30 real-valued features (mean / standard error / "worst" of 10 nuclear measurements), 212 malignant, 357 benign.
* Source: UCI Machine Learning Repository, https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic (licence stated there: CC BY 4.0).
* Original publication: W. N. Street, W. H. Wolberg, O. L. Mangasarian, "Nuclear feature extraction for breast tumor diagnosis",
  IS&T/SPIE Symposium on Electronic Imaging, vol. 1905, pp. 861-870, 1993.
* Label convention in this project: **1 = malignant** (scikit-learn uses 0 = malignant; it is flipped in `src/data_loader.py`).
* No missing values, no duplicate rows (checked in Notebook 01). The data are for research/education only, not clinical use.
