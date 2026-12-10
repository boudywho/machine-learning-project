# Premier League Match Predictor

A leak-free machine learning pipeline that predicts English Premier League match outcomes (Home Win, Draw, Away Win) across 26 seasons (2000/01 to 2025/26), complete with an interactive CLI predictor inside the notebook.

## Files

- `ML_Project.ipynb` — feature engineering, model training, evaluation plots, and CLI match predictor
- `EPL_Match_Data_2000_2026.csv` — 9,880 Premier League matches from 2000/01 through 2025/26

## Approach

Everything is built strictly pre-match so the models never see future data or in-match stats:

- **Chronological split:** Trained on 2001/02–2021/22 (7,957 matches) and tested on 2022/23–2025/26 (1,518 matches). Season 2000/01 is used only to seed prior-season features and Elo ratings.
- **Features (36 total):**
  - Pre-match Elo ratings with margin-of-victory scaling and 25% off-season mean reversion
  - Lagged previous-season points, goal difference, and table position
  - Smoothed current-season PPG
  - Shifted rolling stats over 5, 10, and 20 games (points, goal diff, shot diff, shots-on-target diff, and home/away venue points)
  - Rest days, recent form PPG, matchweek, derby flag, and home-vs-away differentials
- **Models compared:** Logistic Regression, Random Forest, Gradient Boosting, and XGBoost, ranked primarily by **Log Loss** alongside accuracy and weighted F1.

## Results Snapshot (2022/23–2025/26 Test Set)

- **Majority baseline (always Home Win):** 44.40% accuracy
- **Class-prior baseline Log Loss:** 1.0684
- **Best model (Logistic Regression):** 53.56% accuracy, **0.9763 Log Loss** (reaching **70.44% accuracy** on high-confidence picks >= 65%)

## Running It

Open directly in [Google Colab](https://colab.research.google.com/github/boudywho/machine-learning-project/blob/main/ML_Project.ipynb), or run locally:

```bash
git clone [https://github.com/boudywho/machine-learning-project.git](https://github.com/boudywho/machine-learning-project.git)
cd machine-learning-project
pip install pandas numpy scikit-learn xgboost matplotlib seaborn jupyter
jupyter notebook ML_Project.ipynb
```

Run cells 1 through 5 to train and plot results, then run cell 6 to launch the interactive CLI predictor (supports all 20 current teams by number or any of the 46 historical clubs by name, plus model switching).
