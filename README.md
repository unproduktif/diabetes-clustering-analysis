# Diabetes Clustering Analysis

An unsupervised learning notebook that explores patient groupings in the classic Pima Indians Diabetes dataset (`diabetes.csv`, 768 records, 8 numeric health attributes) without using the diabetes outcome label. After cleaning and scaling the data, it reduces it to 2 principal components with PCA and applies three different clustering algorithms — K-Means, Agglomerative (hierarchical) Clustering, and DBSCAN — comparing them with the Silhouette Score to determine which best separates patients by their health profile.

## Features

- Data cleaning: zero values in medically implausible columns (`Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, `BMI`) are treated as missing and imputed with the column median
- Correlation heatmap of all features
- Feature scaling with `StandardScaler`
- Dimensionality reduction to 2 components with PCA for both efficiency and visualization
- **K-Means** clustering with automatic K selection (K = 2–8) via Silhouette Score
- **Agglomerative Clustering** (Ward linkage) with a dendrogram and the same K search
- **DBSCAN** with a grid search over `eps` (0.3–1.1) and `min_samples` (3, 5, 7)
- Side-by-side comparison of all three methods' best Silhouette Scores, with a bar chart
- Written analysis/conclusion: K-Means performed best on this dataset (Silhouette Score ≈ 0.409), ahead of Agglomerative (≈ 0.367) and DBSCAN (≈ 0.344)

## Tech Stack

- **Python** (Jupyter Notebook)
- **Pandas** / **NumPy** — data loading and manipulation
- **scikit-learn** — `StandardScaler`, `PCA`, `KMeans`, `AgglomerativeClustering`, `DBSCAN`, `silhouette_score`
- **SciPy** — `linkage`/`dendrogram` for hierarchical clustering visualization
- **Matplotlib** / **Seaborn** — plots and heatmaps

## Getting Started

### Prerequisites

No `requirements.txt` is included; based on the notebook's imports you will need Python 3 with:

```
pandas numpy matplotlib seaborn scikit-learn scipy
```

Install them with pip:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn scipy
```

### Installation

```bash
git clone https://github.com/unproduktif/diabetes-clustering-analysis.git
cd diabetes-clustering-analysis
```

The dataset (`diabetes.csv`) is already included in the repository.

## Usage

Open and run the notebook top to bottom:

```bash
jupyter notebook clustering.ipynb
```

It will load `diabetes.csv`, clean and scale the data, reduce it with PCA, fit all three clustering models, print/plot the Silhouette Score comparison, and print a written conclusion.

## Project Structure

```
diabetes-clustering-analysis/
├── clustering.ipynb   # full analysis: preprocessing, PCA, K-Means/Agglomerative/DBSCAN, comparison
└── diabetes.csv        # Pima Indians Diabetes dataset (768 rows, 8 features)
```
