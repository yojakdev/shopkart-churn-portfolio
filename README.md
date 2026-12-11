# ShopKart Churn Prediction

**Who should an e-commerce team contact before customers churn?** ShopKart compares four classification models and tests whether targeting customers costs less than contacting everyone. The demo uses fictional customer data and runs without downloads or API keys.

[Open the Jupyter walkthrough](shopkart_walkthrough.ipynb) · [Read the evaluation notes](docs/evaluation.md) · [Run it locally](#run-it-locally)

## What I found

On the 300-customer synthetic test set, logistic regression at the validation-selected cutoff of **0.10** missed just **5 of 111** churners, versus **50** at the default 0.50 cutoff. The lower cutoff reduced modeled cost from **₹95,850 to ₹30,750**. But contacting everyone was cheaper at **₹28,350**. The model's trade-off: **49 fewer contacts** for **₹2,400 more**.

![Modeled cost by policy on the synthetic holdout: no outreach ₹199,800; model at 0.50 ₹95,850; model at 0.10 ₹30,750; alert everyone ₹28,350.](docs/policy-cost.svg)

| Policy | Customers flagged | Churners missed | Modeled cost |
| :--- | ---: | ---: | ---: |
| No outreach | 0 | 111 | ₹199,800 |
| Model at 0.50 | 100 | 50 | ₹95,850 |
| Model at 0.10 | 251 | 5 | ₹30,750 |
| Alert everyone | 300 | 0 | ₹28,350 |

These are simulated costs, not actual savings or evidence that outreach prevents churn.

## How the model was evaluated

| Split | Rows | Used for |
| :--- | ---: | :--- |
| Train | 900 | Fit preprocessing and four models: logistic regression, KNN, SVM, and a decision tree. |
| Validation | 300 | Choose the model and probability cutoff using the cost rule below. |
| Test | 300 | Compare the chosen policy with the default cutoff and the simple baselines. |

The split is stratified to keep churn proportions similar. The scikit-learn pipeline fits imputation, scaling, and one-hot encoding only on training rows. The validation rule charges **₹1,800 per missed churner + ₹150 per false alert**. On the holdout, the selected model had **0.760 ROC-AUC** and **0.631 average precision**.

## Run it locally

Tested on Python 3.12. From the repository folder:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python churn.py
python -m unittest discover -s tests -v
```

The script generates fictional data by default. For Jupyter or VS Code, install `ipykernel` in the same environment and select it as your kernel. The original course dataset is not included.

## Repository guide

| File | What's inside |
| :--- | :--- |
| [`shopkart_walkthrough.ipynb`](shopkart_walkthrough.ipynb) | Explanation and saved demo outputs |
| [`churn.py`](churn.py) | Synthetic data generator, preprocessing, model comparison, and cost evaluation |
| [`tests/test_churn.py`](tests/test_churn.py) | Four checks for the cost formula, cutoff selection, end-to-end flow, and missing columns |
| [`docs/evaluation.md`](docs/evaluation.md) | Reproducibility, assumptions, and what I'd test next |

Adapted from the ShopKart DataQuest course exercise. This portfolio version keeps the course data out of the repo and separates cutoff selection from the final test.
