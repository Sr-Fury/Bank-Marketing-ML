# Bank Marketing Success Prediction

An end-to-end machine learning project that predicts whether a bank customer will subscribe to a term deposit before a planned marketing call.

## Dataset

The [UCI Bank Marketing dataset](https://archive.ics.uci.edu/dataset/222/bank+marketing) contains 45,211 observations, 16 original input features and a binary target (`y`). The notebook downloads the original dataset automatically. Call duration is excluded to avoid using information unavailable before the call.

## Methodology

- Data quality checks and exploratory data analysis
- Feature engineering, one-hot encoding and numerical standardization
- Chronological 70/15/15 train/validation/test split
- Class balancing, time-aware cross-validation and hyperparameter tuning
- Model comparison, held-out test evaluation and permutation importance

Eight model types are compared, including a dummy baseline, logistic regression, decision tree, KNN, Gaussian naive Bayes, linear SVM, random forest and gradient boosting. An optimized random forest provides a ninth configuration.

## Results

Balanced logistic regression was selected using a weighted validation score combining F1, average precision and ROC-AUC.

| Metric | Held-out test result |
|---|---:|
| Accuracy | 60.91% |
| Precision | 50.26% |
| Recall | 60.76% |
| F1-score | 55.01% |
| ROC-AUC | 63.79% |
| Average precision | 49.85% |

See the [model comparison](results/Model_Comparison.csv), [test results](results/Test_Results.csv) and [optimization experiments](results/Optimization_Experiments.csv).

## Visualizations

### Confusion matrix

![Confusion matrix](figures/Confusion_Matrix.png)

### ROC curves (validation)

![ROC curves](figures/ROC_Curves.png)

### Permutation importance

![Feature importance](figures/Feature_Importance.png)

### Chronological learning curve

![Learning curve](figures/Learning_Curve.png)

## Getting started

1. Open `Bank_Marketing_ML_Project.ipynb` in Google Colab.
2. Select Runtime > Run all in a fresh runtime.
3. The notebook downloads the dataset and generates results and documents in the working directory. The archived outputs in this repository are organized separately for browsing.

The notebook targets Colab; its installation and final download cells use Colab-specific functionality. For local Jupyter, create a virtual environment and install `pip install -r requirements.txt`, then adapt the Colab-specific cells. Exact training environment versions have not been recorded; loading the saved joblib pipeline may require matching versions of scikit-learn and its dependencies. Only load trusted joblib files.

## Repository structure

- `data/`: dataset source and download information
- `docs/`: technical report and presentation
- `figures/`: EDA and evaluation graphics
- `models/`: serialized trained pipeline
- `results/`: evaluation and optimization tables

## Limitations

The dataset is historical and exhibits class imbalance and substantial temporal distribution shift. The selected model has modest predictive performance and has not been validated for production deployment. Future work includes external validation, calibration and additional feature engineering.

## Author

Gor Chalyan
