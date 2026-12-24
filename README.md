<div align="center">

<h2>Université Française en Arménie (UFAR)</h2>

<p>University Machine Learning Project</p>

<p>
  <strong>Author:</strong> Gor Chalyan<br>
  <strong>Supervisors:</strong> Dr. Varazdat Avetisyan, Dr. Varuzhan Baghdasaryan<br>
  <strong>Academic Year:</strong> 2026–2027
</p>

<hr>

<img src="figures/readme/bank-marketing.svg" width="100%" alt="Bank Marketing · Predicting term deposit subscriptions. Subscription rates rose from 5.81% in training to 11.52% in validation and 39.34% in testing.">

**Can we predict whether a customer will subscribe to a term deposit before the call begins?**

[![Open in Colab](figures/readme/colab.svg)](https://colab.research.google.com/github/Sr-Fury/Bank-Marketing-ML/blob/main/Bank_Marketing_ML_Project.ipynb)
[![Report PDF](figures/readme/report.svg)](docs/Technical_Report.pdf)
[![Slides PDF](figures/readme/slides.svg)](docs/Presentation.pdf)
[![Python script](figures/readme/script.svg)](bank_marketing.py)
[![Try the demo](figures/readme/demo.svg)](#interactive-demo)

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?style=flat-square&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=flat-square&logo=jupyter&logoColor=white)

[Results](#results) · [Demo](#interactive-demo) · [Dataset](#dataset) · [Methodology](#methodology) · [Models](#model-comparison) · [Run the project](#run-the-project) · [Files](#project-files)

</div>

## Results

Balanced logistic regression identified **1,621 of 2,668 subscribers** in the last 6,782 records. It also flagged 1,604 people who did not subscribe. A bank deciding whom to call would need to weigh the value of reaching those subscribers against the cost of the other calls.

![Among 2,668 subscribers, the classifier found 1,621 and missed 1,047. Among 4,114 non-subscribers, it correctly skipped 2,510 and flagged 1,604.](figures/readme/test-outcomes.svg)

**Why does 60.91% accuracy matter?** Predicting “no” every time gets 60.66% of test records right and misses every subscriber. The selected model gets just 17 more answers right overall, but finds 60.76% of subscribers. Accuracy alone hides that trade-off.

| Metric | Validation | Final test | What it measures |
|---|---:|---:|---|
| Accuracy | 70.88% | **60.91%** | Share of all predictions that were correct |
| Precision | 20.42% | **50.26%** | Share of flagged records that led to a subscription |
| Recall | 52.75% | **60.76%** | Share of actual subscribers found |
| F1 score | 29.44% | **55.01%** | Harmonic mean of precision and recall |
| ROC-AUC | 0.6674 | **0.6379** | How often a subscriber ranks ahead of a non-subscriber |
| Average precision | 0.2516 | **0.4985** | Precision averaged over increases in recall |

The two periods have the same number of records, but subscriptions rose from **781 to 2,668**. That change helps explain why precision and F1 rose while accuracy fell. The higher test F1 alone gives little evidence that the model will perform better in future campaigns.

[Full test metrics](results/Test_Results.csv) · [Confusion matrix](figures/Confusion_Matrix.png) · [Validation curves](figures/Precision_Recall_Curves.png)

## Interactive demo

[Open the demo file](docs/Threshold_Demo.html), select **Download raw file** on GitHub, then open the downloaded HTML in a browser. It runs offline and uses only [aggregate validation counts](results/Validation_Thresholds.csv). No installation or customer data entry is needed.

Try raising the cutoff from **0.50 to 0.70**. The number of flagged records falls from 2,018 to 1,445. That would mean 573 fewer calls if the bank called every flagged customer, with 78 fewer subscribers identified. The published test results use the original decision rule.

[![Interactive demo showing 2,018 validation records flagged at a cutoff of 0.50, with 412 subscribers found](figures/readme/threshold-demo.png)](docs/Threshold_Demo.html)

## Dataset

The [UCI Bank Marketing dataset](https://archive.ics.uci.edu/dataset/222/bank+marketing) records telephone campaigns at a Portuguese bank. This project uses the original, date-ordered `bank-full.csv`. The target `y` indicates whether the customer subscribed to a term deposit.

| Period | Records | Subscriptions | Subscription rate | Purpose |
|---|---:|---:|---:|---|
| Training | 31,647 | 1,840 | 5.81% | Fit pipelines and tune the forest |
| Validation | 6,782 | 781 | 11.52% | Compare and select models |
| Test | 6,782 | 2,668 | 39.34% | Evaluate the selected model |
| **Total** | **45,211** | **5,289** | **11.70%** | |

### What was known before the call?

The bank knows the customer's recorded account and loan details, previous campaign history and, by assumption, the scheduled contact date, channel and attempt number. One of the 16 original inputs, `duration`, is measured after the conversation. Including it would leak information into a pre-call prediction.

### What did the training data show?

Only **81** training records had a successful previous campaign. Of those, **15** subscribed again, a rate of **18.52%**. The approximate 95% Wilson interval spans **11.56% to 28.33%**. That wide range is a reason to show group size alongside the percentage. The interval assumes independent records, an assumption we cannot verify without customer IDs.

[Outcome rates and intervals](results/Previous_Outcome.csv) · [Subscription rates by occupation](figures/EDA_Group_Rates.png) · [Numerical distributions](figures/Numerical_Distributions.png)

## Methodology

1. **Check the data.** The original CSV has no null cells or exact duplicate rows. Keep `unknown` as a category, preserve negative balances and treat `pdays = -1` as no prior contact.
2. **Preserve time order.** Split the rows 70/15/15 without shuffling. Explore relationships on the training period.
3. **Build the features.** Add flags for prior contact, negative balance and any housing or personal loan. This produces 18 inputs before one-hot encoding.
4. **Fit each pipeline.** Scale numerical inputs and one-hot encode categorical values inside each training fold. Unseen categories are ignored at prediction time.
5. **Tune the random forest.** Compare 50 or 100 trees at depths 6 and 10 with three expanding training windows. The highest mean F1 came from 100 trees at depth 6.
6. **Select and evaluate.** Rank the nine configurations on validation data. Evaluate the winning training pipeline once on the final period, keeping its decision rule fixed.

## Model comparison

The selection score gives **50% weight to F1, 30% to average precision and 20% to ROC-AUC**. F1 gets the largest weight because finding subscribers and limiting false alarms both matter. The other two metrics describe rankings across thresholds.

| Model | Validation F1 | Average precision | ROC-AUC | Score |
|---|---:|---:|---:|---:|
| **Balanced logistic regression** | **0.2944** | **0.2516** | **0.6674** | **0.3561** |
| Linear SVM | 0.2923 | 0.2496 | 0.6662 | 0.3543 |
| Tuned random forest | 0.2680 | 0.2244 | 0.6526 | 0.3318 |
| Gaussian naive Bayes | 0.2713 | 0.1867 | 0.6554 | 0.3228 |
| Random forest | 0.2501 | 0.2151 | 0.6429 | 0.3182 |
| Decision tree | 0.2365 | 0.1578 | 0.5835 | 0.2823 |
| Gradient boosting | 0.0487 | 0.1921 | 0.6396 | 0.2099 |
| K-nearest neighbors | 0.0386 | 0.1342 | 0.5467 | 0.1689 |
| Always-no baseline | 0.0000 | 0.1152 | 0.5000 | 0.1345 |

Logistic regression narrowly led the linear SVM. The always-no baseline achieved **88.48% validation accuracy** while finding zero subscribers. This is why the project ranks models by the combined score.

<details>
<summary><strong>Class weighting, feature selection and regularization</strong></summary>

| Logistic regression experiment | Validation F1 | Average precision |
|---|---:|---:|
| Balanced weights | 0.2944 | 0.2516 |
| No class weights | 0.0000 | 0.2633 |
| No engineered flags | 0.2952 | 0.2534 |
| Stronger regularization | 0.2778 | 0.2331 |
| Select 15 encoded inputs | 0.2786 | 0.2471 |

Without class weights, the model still ranked some subscribers highly but made no positive predictions at its default cutoff. Removing the three engineered flags slightly improved F1. These experiments took place after the original test results were seen, so they did not change the chosen model.

[Experiment table](results/Optimization_Experiments.csv) · [Learning curve](figures/Learning_Curve.png)

</details>

<details>
<summary><strong>Validation ROC and precision–recall curves</strong></summary>

![ROC curves](figures/ROC_Curves.png)

![Precision–recall curves](figures/Precision_Recall_Curves.png)

</details>

[Full comparison with cross-validation scores and timings](results/Model_Comparison.csv)

## Which features mattered?

Shuffling **month** reduced validation F1 by 0.0876 on average. The next largest drops came from previous campaign outcome (`poutcome`, 0.0215) and days since previous contact (`pdays`, 0.0206). The strong month effect may capture changes in whom the bank contacted over time. It does not tell the bank that moving a call to another month will cause a subscription.

<details>
<summary><strong>View the top 15 features</strong></summary>

![Validation permutation importance](figures/Feature_Importance.png)

</details>

[All 18 inputs and variability over five shuffles](results/Feature_Importance.csv)

## Run the project

### Google Colab

Open the [notebook in Colab](https://colab.research.google.com/github/Sr-Fury/Bank-Marketing-ML/blob/main/Bank_Marketing_ML_Project.ipynb) and choose **Runtime → Run all**. The notebook downloads the dataset, runs the analysis and exports a ZIP of the results. It also works in local Jupyter.

### Ubuntu and Python 3.12

```bash
git clone https://github.com/Sr-Fury/Bank-Marketing-ML.git
cd Bank-Marketing-ML
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python bank_marketing.py --quick
```

The quick run fits balanced logistic regression, evaluates it and writes to `quick_run/`. For all nine configurations, run the following command in the same environment.

```bash
python bank_marketing.py
```

The full script saves tables and a newly trained model in `outputs/`. For the plots, editable report and slides, run the notebook.

```bash
python -m pip install jupyterlab
python -m jupyterlab Bank_Marketing_ML_Project.ipynb
```

After the quick run, `python -m unittest discover -s tests -v` checks the split, engineered features, model ranking, cutoff counts and test metrics.

The first run downloads [the source CSV](data/README.md) unless a local copy is available. The archived tables stay in `results/`. A repeat run with the pinned packages reproduced all six final test metrics and the same ranking. The gradient boosting average precision rounded to 0.1920 in that run and 0.1921 in the original. Execution times depend on hardware.

## Project files

| Resource | Contents |
|---|---|
| [Notebook](Bank_Marketing_ML_Project.ipynb) · [Python](bank_marketing.py) | Executed analysis and command-line benchmark |
| [Technical report](docs/Technical_Report.pdf) · [Word](docs/Technical_Report.docx) | Methodology, experiments and interpretation |
| [Presentation](docs/Presentation.pdf) · [PowerPoint](docs/Presentation.pptx) | Slides for the project defense |
| [Figures](figures/) · [Results](results/) | Charts and machine-readable tables |
| [Saved pipeline](models/Trained_Model.joblib) | Scikit-learn 1.6.1 model with preprocessing. Only load trusted joblib files. |
| [Requirements](requirements.txt) · [Data guide](data/README.md) | Tested packages and dataset instructions |

## Limitations and next steps

The data describe one bank's historical campaigns. Exact years and customer identifiers are absent. We cannot isolate repeat customers or measure the causal effect of calling. The steep rise in subscription rates makes it risky to assume that the same decision rule will work in a new campaign.

A useful next experiment would set a call budget, select a cutoff on a recent validation period and evaluate it on a new campaign. This would also allow checks of probability calibration, costs and performance across customer groups.

## References

- Moro, S., Rita, P., & Cortez, P. (2014). [Bank Marketing](https://doi.org/10.24432/C5K306). UCI Machine Learning Repository. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- Moro, S., Cortez, P., & Rita, P. (2014). [A data-driven approach to predict the success of bank telemarketing](https://doi.org/10.1016/j.dss.2014.03.001). *Decision Support Systems, 62*, 22–31.
- Scikit-learn documentation on [time series splits](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html) and [permutation importance](https://scikit-learn.org/stable/modules/permutation_importance.html).

---

**[Gor Chalyan](https://github.com/Sr-Fury)** · French University in Armenia (UFAR)<br>
Algorithms and Programming Systems (Machine Learning) · Dr. Varazdat Avetisyan · 2026–2027

[Back to top](#readme)
