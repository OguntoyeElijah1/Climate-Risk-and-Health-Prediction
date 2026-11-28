# Climate Risk and Health Prediction Using Machine Learning

**DSA Project 1 | Binary classification | Uganda mortality and climate-related data**

## Project overview

This project develops and evaluates a supervised machine learning pipeline to classify mortality records from a supplied Uganda dataset according to the target label `is_climate_sensitive`. It investigates the predictive contribution of demographic, geographical, temporal, and climate-related features using geographical group-aware evaluation.

**Scope:** This is a research-oriented classification exercise on supplied labels. It **does not** predict whether a person will die, establish that climate caused a death, or produce a clinically validated health-risk assessment.

## Dataset

| Dataset | Records | Original columns | Target available? |
|---|---:|---:|---|
| `Train (1).csv` | 3,146 | 13 | Yes |
| `Test.csv` | 1,030 | 12 | No |

The training target distribution is **2,047 class-1 records (65.1%)** and **1,099 class-0 records (34.9%)**. The 11 modeling inputs are `age`, `avg_temperature`, `max_temperature`, `min_temperature`, `precipitation`, `latitude`, `longitude`, `death_month`, `death_year`, `gender`, and `zone`. The month and year are derived from `deathdate`. The record `ID` is excluded as a predictor; location information supports geographical grouping.

Supporting source files are `Project Description.docx`, `data_dictionary.csv`, and `downloaded_climate_features_data_dictionary.csv`. These are project-provided materials; inspect their permissions before publishing or redistributing them.

## Methodology

1. **Exploratory analysis:** Inspect the schema, missing values, class balance, age, dates, climate measures, and location coverage.
2. **Geographical validation:** Consolidate inconsistent location descriptions into **38 groups** (from 39 distinct training location labels) and use five-fold `GroupKFold`, keeping groups separate between each training and validation fold.
3. **Feature engineering:** Extract `death_month` and `death_year` and select 11 model inputs.
4. **Leakage-aware preprocessing:** Within each cross-validation training fold, impute numeric values with the median and standardize them; impute categorical values using the most frequent category and apply one-hot encoding with unknown-category handling.
5. **Model comparison:** Evaluate a majority-class baseline, age-only Logistic Regression, full Logistic Regression, Random Forest, and Histogram-Based Gradient Boosting.
6. **Optimization and interpretation:** Tune Logistic Regression regularization, investigate out-of-fold errors, inspect coefficients, run feature ablations, and compare classification thresholds.
7. **Final outputs:** Fit the selected pipeline on labeled training data, generate predictions for all 1,030 unlabeled test records, save files, and preserve the model with `joblib`.

## Model comparison

Mean five-fold grouped cross-validation results:

| Model | F1-score | ROC-AUC |
|---|---:|---:|
| Majority-class baseline | 0.7883 | 0.5000 |
| Age-only Logistic Regression | 0.8101 | 0.7339 |
| Full Logistic Regression | 0.8193 | 0.8038 |
| Random Forest | 0.8012 | 0.8047 |
| Histogram-Based Gradient Boosting | 0.7906 | 0.7993 |
| **Tuned Logistic Regression (`C=0.1`)** | **0.8197** | **0.8041** |

The selected classifier uses **Logistic Regression**, `C=0.1`, `max_iter=2000`, `random_state=42`, and a **0.50** decision threshold. Tuned-model results are estimates from grouped cross-validation on the labeled training data, **not** measured accuracy on the unlabeled test dataset.

## Interpretation and principal findings

- The model performs better at identifying class 1 than class 0. Its out-of-fold confusion matrix contains **541 true negatives**, **558 false positives**, **238 false negatives**, and **1,809 true positives**.
- **Age and death year** have prominent standardized numerical coefficients in the fitted Logistic Regression model; coefficients are associations, not causal effects.
- Removing the four available climate measurements changes mean grouped-CV F1 from **0.8197** to **0.8187**. The climate-only configuration has ROC-AUC **0.5101**, close to chance-level discrimination. Thus, in this dataset and model design, the available climate measurements add little predictive information beyond non-climate inputs. This does **not** imply that climate has no effect on health.
- The final test classification file contains **795 predicted class-1** and **235 predicted class-0** records. True test labels were not provided, so no independent test F1-score or test ROC-AUC can be reported.

## Project files

Recommended repository layout (include only the files you are authorized to publish):

```text
Climate-Risk-and-Health-Prediction/
├── README.md
├── Climate_Risk_and_Health_Prediction_Final.ipynb
├── requirements.txt
└── model_outputs/
    ├── consolidated_model_comparison.csv
    └── figures/
        ├── model_comparison.png
        └── feature_ablation.png
```

Additional files retained in the private Google Drive project folder include the original datasets and documentation, `climate_risk_test_predictions.csv`, `climate_risk_detailed_predictions.csv`, and `climate_risk_model.joblib`. Do not publish record-level mortality data or prediction files until their sharing permissions and disclosure risks have been reviewed. A `.joblib` model should only be loaded from a trusted source.

### Visualizations

Once the `figures` folder has been uploaded using the layout shown above, GitHub will display these images:

![Comparison of model F1-score and ROC-AUC](model_outputs/figures/model_comparison.png)

![Feature ablation comparison](model_outputs/figures/feature_ablation.png)

## Environment and reproducibility

**Verified Colab environment:** Python **3.13.18**. The project's `requirements.txt` records the tested package versions for pandas, NumPy, scikit-learn, Matplotlib, Seaborn, python-docx, and joblib.

For a Google Colab run:

1. Open `Climate_Risk_and_Health_Prediction_Final.ipynb` in Colab.
2. Connect to a Python runtime and install dependencies using `!pip install -r requirements.txt` after making the manifest available in that runtime. Alternatively, use the notebook's existing package-installation cell for `python-docx`.
3. Mount Google Drive **before** the first cell that accesses the project data:

   ```python
   from google.colab import drive
   drive.mount('/content/drive')
   ```

4. Ensure the five supplied input files are available in the notebook's expected folder:

   ```text
   /content/drive/MyDrive/Climate_Risk_Health_Project/Climate Risk and Health Prediction/
   ```

5. Follow the notebook stages in order. **Do not run the entire notebook indiscriminately in a folder containing verified outputs**: some cells retrain models or write output files. Use a separate working directory for a complete rerun.

### Verification status

- **17/17 artifact and consistency checks passed:** datasets, dependency manifest, saved model, model comparison, figures, and prediction files were present and consistent.
- Reloading `model_outputs/climate_risk_model.joblib` reproduced **all 1,030 original binary predictions** in the recorded environment.
- This confirms **saved-artifact reproducibility**, not yet independently verified **clean-runtime, top-to-bottom notebook execution**.

## Limitations

The target-label assignment process is not fully documented. Four available climate measurements may not capture extreme or cumulative exposures. Different locations can share spatial dependencies even under grouped validation. The evaluation is not a chronological or independently labeled external test. Class-0 recall is weaker than class-1 recall, and threshold assessment using the same out-of-fold predictions can introduce selection bias. These findings cannot establish causation or support clinical deployment.

## Next steps

Document target labeling, assess independent spatial and temporal validation, explore appropriate additional environmental features, examine probability calibration and class-specific errors, and perform a controlled clean-runtime reproduction before claiming complete end-to-end reproducibility.

## Tools

Python, Google Colab, pandas, NumPy, scikit-learn, Matplotlib, Seaborn, python-docx, and joblib.

## Acknowledgment

Developed as **Data Science Africa (DSA) Project 1**, using project-provided data and instructions.
