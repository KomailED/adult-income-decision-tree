# 💰 Adult Income Prediction with Decision Trees

A `DecisionTreeClassifier` that predicts whether an individual's annual income exceeds **$50K**, based on demographic and employment attributes from the classic UCI **Adult / Census Income** dataset — covering the full pipeline from cleaning through hyperparameter tuning to feature-importance interpretation.

> Built as an exercise for **Session 6** of the Machine Learning course at [**Mojtame Fanni Tehran (MFT)**](https://mftplus.com).

---

## 🧠 How It Works

1. **Load & initial EDA:** load the raw data and replace the dataset's `"?"` missing-value placeholder with proper `NaN`. A raw, untouched copy (`org_df`) is kept for reference while `df` becomes the working copy. Inspect shape, dtypes, summary statistics, missing values, duplicate rows, and the class balance of the target (`income`) before making any changes.
2. **Data cleaning:**
   - Drop rows with missing values — preferred over imputation here, since the missing proportion is small relative to dataset size and imputing categorical fields (`workclass`, `occupation`, `native-country`) risks introducing artificial patterns.
   - Drop duplicate rows.
   - Drop `fnlwgt` (a census sampling weight with no individual predictive value) and `educational-num` (a numeric duplicate of the `education` column).
   - Reset the index for clean, contiguous row numbering.
3. **Visual EDA on the cleaned data:** histograms and boxplots for numerical features (`age`, `capital-gain`, `capital-loss`, `hours-per-week`) to check distribution shape and outliers; bar plots for categorical feature frequencies (including the target); a correlation heatmap across numerical features for early multicollinearity intuition.
4. **Train/test split:** encode the binary target with `LabelEncoder`, then an 80/20 **stratified** split (`stratify=y`, `random_state=42`) to preserve the (imbalanced) class proportions in both sets.
5. **Baseline model:** categorical features are one-hot encoded (`handle_unknown="ignore"`) via `ColumnTransformer`, combined with an unconstrained `DecisionTreeClassifier` into a single `Pipeline` — keeping preprocessing consistent between train/test and avoiding leakage. Evaluated with `classification_report`, paying particular attention to precision/recall on the minority class (`>50K`) rather than raw accuracy. The tree (truncated to depth 5 for readability) is plotted and saved as `baseline_model.png`, visually confirming a tendency to overfit.
6. **Hyperparameter tuning:** `GridSearchCV` (5-fold CV, `scoring="f1_macro"` — more robust than accuracy under class imbalance) searches over split criterion, depth, leaf/split sample thresholds, feature sampling, minimum impurity decrease, and `class_weight`. The best pipeline is persisted with `joblib` (`best_estimator.pkl`) so it can be reloaded without retraining.
7. **Evaluate the tuned model** the same way as the baseline, to directly compare how tuning affected the train/test performance gap. The tuned tree (up to depth 10) is plotted and saved as `best_model.png`.
8. **Feature importance:** extract `feature_importances_` from the tuned tree (post one-hot encoding) and visualize the **top 20** most influential features as a horizontal bar chart — surfacing which demographic/employment attributes most drive the income prediction.

## 📊 Dataset

Not included in this repo. Expected as `adult.csv` in the project root — downloaded separately from Kaggle: [`wenruliu/adult-income-dataset`](https://www.kaggle.com/datasets/wenruliu/adult-income-dataset), a cleaned version of the UCI Adult / Census Income dataset (48,842 records, 14 attributes from the 1994 US Census).

## 🛠️ Tech Stack

- Python 3
- [pandas](https://pandas.pydata.org/) & [NumPy](https://numpy.org/) — data handling
- [scikit-learn](https://scikit-learn.org/) — `Pipeline`, `ColumnTransformer`, `DecisionTreeClassifier`, `GridSearchCV`, `LabelEncoder`, `OneHotEncoder`, metrics
- [joblib](https://joblib.readthedocs.io/) — model persistence
- [matplotlib](https://matplotlib.org/) & [seaborn](https://seaborn.pydata.org/) — visualization
- Jupyter Notebook

## 📁 Project Structure

```
Adult Income Prediction/
├── income.ipynb          # Main notebook: EDA, cleaning, baseline model, tuning, feature importance
├── adult.csv              # Dataset (download separately from Kaggle — not included)
├── best_estimator.pkl     # Best pipeline found by GridSearchCV, saved with joblib (skip retraining)
├── baseline_model.png     # Saved visualization of the unconstrained baseline tree (depth-5 view)
├── best_model.png         # Saved visualization of the tuned tree (depth-10 view)
└── README.md
```

## 🚀 Getting Started

### Prerequisites

- Python 3.9+
- Jupyter Notebook / JupyterLab (or VS Code with the Jupyter extension)
- A [Kaggle account](https://www.kaggle.com/) to download the dataset

### Installation

```bash
git clone https://github.com/KomailED/adult-income-decision-tree.git
cd adult-income-decision-tree
python -m venv venv
source venv/bin/activate      # on Windows: venv\Scripts\activate
pip install pandas numpy matplotlib seaborn scikit-learn joblib jupyter
```

Download [`adult.csv`](https://www.kaggle.com/datasets/wenruliu/adult-income-dataset) from Kaggle and place it in the project root before running the notebook.

### Usage

1. Open `income.ipynb` in Jupyter or VS Code.
2. Run all cells in order. The `GridSearchCV` step searches a fairly large parameter grid and may take a while.
3. To skip retraining, load the saved best pipeline directly: `joblib.load("best_estimator.pkl")`, then jump to the evaluation/feature-importance cells.
4. Review the classification reports, the two saved tree visualizations, and the top-20 feature importance chart.

## 📌 Notes & Possible Improvements

- The notebook's final summary table and "top features" bullet are left as fill-in-the-blank placeholders — fill them in with your actual run's F1 scores and top features once you've executed the full pipeline.
- Rows with missing values are dropped rather than imputed; if missingness isn't random (e.g., concentrated in specific occupations/countries), this could introduce bias worth checking.
- A single Decision Tree has an inherent variance ceiling. Comparing against ensemble methods (Random Forest, XGBoost/LightGBM) would likely improve both performance and robustness of the feature importance ranking.

## 📄 License

This project is for educational purposes as part of the MFT Machine Learning course.

## 🙏 Acknowledgements

- Dataset: [Adult Income Dataset](https://www.kaggle.com/datasets/wenruliu/adult-income-dataset) (Kaggle, by Wenru Liu) — a cleaned version of the UCI Adult / Census Income dataset.
- Course: Machine Learning — Session 6, [Mojtame Fanni Tehran (MFT)](https://mftplus.com)
