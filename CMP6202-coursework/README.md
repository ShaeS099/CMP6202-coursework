# Predicting Term-Deposit Subscription Before the Call

CMP6202 Artificial Intelligence and Machine Learning, Individual Coursework (D2), 2026–27, Birmingham City University. Student ID: 2426215.

## Project aim

A Portuguese bank phoned customers to sell a term deposit, and only about 1 in 9 said yes. I built a classification model that predicts, **before a call is made**, which customers are most likely to subscribe, so the bank can call the best prospects first and waste fewer calls.

- **Task:** supervised binary classification
- **Target:** `y`, whether the customer subscribed (1 = yes)
- **Audience:** a marketing operations manager, plus the data science lead who would review the method

## Research questions

1. **RQ1:** Can pre-call information identify subscribers much better than chance (measured with PR-AUC and recall, not accuracy)?
2. **RQ2 (H2):** Customers contacted when the 3-month Euribor rate was lower subscribed more often.
3. **RQ3 (H3):** Customers whose previous campaign succeeded subscribe far more often than others.

## Dataset

| | |
|---|---|
| Name | Bank Marketing, `bank-additional.csv` (the official 10% sample of `bank-additional-full.csv`) |
| Source | UCI Machine Learning Repository: https://archive.ics.uci.edu/dataset/222/bank+marketing |
| Size | 4,119 rows × 21 columns (20 inputs + target) |
| Licence | Creative Commons Attribution 4.0 International (CC BY 4.0). Academic use and redistribution are permitted with attribution, so the file is included in `data/raw/`. |
| Accessed | 5 November 2026 |

Moro, S., Rita, P. and Cortez, P. (2014) *Bank Marketing* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5K306

Moro, S., Cortez, P. and Rita, P. (2014) 'A data-driven approach to predict the success of bank telemarketing', *Decision Support Systems*, 62, pp. 22–31. https://doi.org/10.1016/j.dss.2014.03.001

## Main results (824 unseen test customers)

| Model | PR-AUC | ROC-AUC | Calls made | Profit* |
|---|---|---|---|---|
| Baseline (always "no") | 0.109 | 0.500 | 0 | £0 |
| Call everyone | – | – | 824 | £380 |
| **Final model** (calibrated Logistic Regression, threshold 0.13) | **0.424** | **0.790** | **132** | **£1,940** |

*Profit assumes £5 per call and £50 per subscription. Both are variables in the notebook (`CALL_COST`, `SALE_VALUE`).

## Repository structure

```
CMP6202-coursework/
├── data/raw/bank-additional.csv        # the dataset (CC BY 4.0)
├── notebooks/CMP6202_Coursework.ipynb  # the full annotated notebook, with outputs
├── figures/                            # every chart the notebook saves (used in the report)
├── report/CMP6202_Report_2426215.docx  # the written report
├── requirements.txt                    # library versions the notebook was tested with
└── README.md
```

The notebook follows the 11-step pipeline from the module labs. Sections 1–14 cover the problem, split, EDA, hypothesis tests, preprocessing and a 7-model comparison. Sections 15–27 cover tuning (grid and randomized search), nested cross-validation, imbalance strategies, a feature ablation, a corrected t-test, calibration, a cost-based threshold, the final test, a gains chart, SHAP and a fairness check.

## How to run

**Option 1: Google Colab (easiest).** Open `notebooks/CMP6202_Coursework.ipynb` in Colab and choose *Runtime → Run all*. If the CSV isn't in Google Drive, the notebook downloads it from UCI automatically. A full run takes about 4–5 minutes.

**Option 2: locally (Python 3.11+).**

```bash
git clone https://github.com/ShaeS099/CMP6202-coursework.git
cd CMP6202-coursework
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook notebooks/CMP6202_Coursework.ipynb
```

The notebook finds the dataset in `data/raw/` whether it is run from the repository root or from `notebooks/`. Every split, model and resample uses `random_state=42`, so the results reproduce exactly.
