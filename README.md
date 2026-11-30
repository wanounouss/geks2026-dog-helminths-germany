# Helminths in a sample of privately owned dogs with outdoor access in Germany – statistical analysis

Code for the statistical analysis of the manuscript *"Gastrointestinal and Respiratory Helminths in a sample of Privately Owned Dogs with Outdoor Access in
Germany: Prevalence and Associations with Hunting Use and Owner-Reported Data"* (Geks et al., submitted to *Pets*).

The analysis relates the infection status of each dog (faecal flotation examined by parasitologists) to
owner-reported questionnaire data, using univariable association tests and a multivariable logistic
regression (Table 4 of the manuscript).

## Data

The data are **not included** in this repository. They are available from the authors on reasonable
request. To reproduce the analysis, place the raw data file in `data/raw/`:

```
data/raw/Geks2026_raw_daten.xlsx
```

## Repository structure

```
├── data/
│   ├── raw/              # raw data (not versioned)
│   └── preprocessed/     # created by notebook 01 (not versioned)
├── figures/              # figures created by the notebooks
├── notebooks/
│   ├── 01_preprocessing.ipynb
│   ├── 02_predictor_correlations.ipynb
│   └── 03_analysis.ipynb
├── src/
│   ├── variables.py
│   ├── predictor_correlations.py
│   ├── chi2_screen.py
│   └── glm_utils.py
└── requirements.txt
```

### Notebooks (run in this order, from the `notebooks/` folder)

1. **`01_preprocessing.ipynb`** – loads the raw data, renames and recodes the variables (missing answers
   stay missing; age at questionnaire completion) and saves `data/preprocessed/dogs_preprocessed.csv`.
2. **`02_predictor_correlations.ipynb`** – associations among all candidate predictors, computed without
   reference to infection status (Cramér's V, correlation ratio η, Spearman's ρ), clusters of strongly
   associated variables and a heatmap (`figures/predictor_associations.png`). Used to avoid redundant
   variables in the multivariable model.
3. **`03_analysis.ipynb`** – exploratory models by group of variables, merging of categories without any
   infected dog, univariable tests with Holm correction, and the multivariable logistic regression
   (likelihood-ratio tests, profile-likelihood confidence intervals, convergence and separation
   diagnostics, dogs excluded for missing data).

### Modules (`src/`)

- **`variables.py`** – name of the response variable and of the questionnaire variables, by group.
- **`predictor_correlations.py`** – association measures among predictors of mixed types, sparse-level
  check, Theil's U, generalised VIF, clustering and heatmap.
- **`chi2_screen.py`** – univariable tests between a categorical predictor and the binary response
  (χ², Fisher's exact or permutation test, trend test, odds ratios vs. a reference level).
- **`glm_utils.py`** – logistic regression (binomial GLM) fitting, likelihood-ratio tests and
  profile-likelihood confidence intervals.

## Installation

Python ≥ 3.10.

```bash
pip install -r requirements.txt
cd notebooks
jupyter notebook
```
