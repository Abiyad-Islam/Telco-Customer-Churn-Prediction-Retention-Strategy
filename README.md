# 📉 Telco Customer Churn: Prediction & Retention Strategy

[![Live App](https://img.shields.io/badge/Live%20App-Open%20in%20Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://telco-customer-churn-prediction-retention-strategy-pmtwlhyuy4h.streamlit.app/)
![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)
![License](https://img.shields.io/badge/License-Apache%202.0-blue)

An end-to-end business analytics project that predicts which telecom customers are about to leave, explains why, and estimates what a targeted retention campaign is worth.

![Cumulative gains](images/cumulative_gains.png)

> ### 🎯 The bottom line
> Contacting the **20% highest-risk customers** reaches **50% of all churners**, **2.5× better than random**. With a $50 offer, that is worth an estimated **$13,850 net benefit per 1,409 customers**, peaking at **$15,500** when the top 40% are targeted.
>
> 👉 **[Try the live app](https://telco-customer-churn-prediction-retention-strategy-pmtwlhyuy4h.streamlit.app/)**: score a customer or run your own campaign scenario.

---

## 📌 Business problem

**26.5%** of the provider's customers left within the last month. Keeping a customer costs far less than winning a new one, so the retention team needs answers to three questions:

1. **Who** is most likely to churn?
2. **Why** do they churn?
3. **Is it worth acting**, and on how many customers?

## 🧰 What's inside

| Stage | What was done |
|---|---|
| **Data cleaning** | Fixed `TotalCharges` stored as text. 11 blanks belonged to tenure-0 customers and were set to $0 |
| **Exploratory analysis** | Churn rates by contract, services, payment method, tenure and charges |
| **Modelling** | Scikit-learn pipeline (scaling + one-hot encoding). Logistic Regression, Random Forest and Gradient Boosting compared with 5-fold stratified cross-validation |
| **Evaluation** | Held-out test set: ROC-AUC, precision/recall, decision-threshold trade-off |
| **Explainability** | Model coefficients turned into churn drivers and business actions |
| **Business impact** | Cumulative gains, net-benefit optimisation, sensitivity analysis on offer cost and success rate |
| **Deployment** | Interactive Streamlit app: customer risk scorer + campaign simulator |

## 🗂 Data

| Dataset | Source | Used for |
|---|---|---|
| Telco Customer Churn: 7,043 customers × 21 columns | [Kaggle (blastchar)](https://www.kaggle.com/datasets/blastchar/telco-customer-churn), originally IBM sample data | Demographics, services, contract and billing details, tenure, charges, churn flag |

## 🔍 Key insights

![Churn by category](images/churn_by_category.png)

- **Contract type is the strongest separator.** Month-to-month customers churn at **42.7%**, compared with **2.8%** on two-year contracts.
- **The first year is the danger zone.** **47.4%** of customers with ≤12 months' tenure churn.
- **Fibre optic** (42%) and **electronic-check** (45%) customers churn well above the 26.5% average.
- Customers **without tech support or online security** churn at about **42%**, compared with about **15%** for those who have them.
- **Senior citizens** churn at **42%**, compared with **24%** for other customers.

![Churn drivers](images/churn_drivers.png)

## 📈 Model performance

| Model | 5-fold CV ROC-AUC |
|---|---|
| **Logistic Regression** ✅ | **0.846** ± 0.012 |
| Random Forest | 0.845 ± 0.009 |
| Gradient Boosting | 0.835 ± 0.007 |

Logistic Regression performed as well as the tree models and is fully interpretable, so it was selected.

| Test-set metric | Value |
|---|---|
| ROC-AUC | **0.842** |
| Recall on churners (threshold 0.5) | 78% |
| Precision on churners (threshold 0.5) | 50% |
| Churners reached in top 10% / 20% / 30% | 28% / 50% / 65% |

## 💰 Business impact

Assumptions: **$50** offer cost · **$500** value per retained customer · **30%** of contacted churners retained.

![Benefit by share targeted](images/benefit_by_target.png)

**Sensitivity of the top-20% campaign (net benefit, test set):**

| Offer cost | 20% retained | 30% retained | 40% retained |
|---|---|---|---|
| $25 | $11,575 | $20,875 | $30,175 |
| $50 | $4,550 | **$13,850** | $23,150 |
| $75 | −$2,475 | $6,825 | $16,125 |
| $100 | −$9,500 | −$200 | $9,100 |

The campaign pays off when the offer is cheap or effective. It loses money at **$75+ offers with low retention**, so the offer should be piloted before rollout.

## ✅ Recommendations

| Driver | Action |
|---|---|
| Month-to-month contracts | Incentivise migration to 12/24-month contracts for high-risk customers |
| First 12 months | Structured onboarding with check-ins at 1, 3 and 6 months |
| No tech support / security | Free trial of add-ons for high-risk customers |
| Electronic-check payment | Incentive to switch to automatic payment |
| Fibre optic | Review pricing and service quality of the fibre product |

## 🖥 Interactive app

**[▶ Open the live app](https://telco-customer-churn-prediction-retention-strategy-pmtwlhyuy4h.streamlit.app/)**

| Score a customer | Simulate a campaign |
|---|---|
| ![Risk scorer](images/app_scorer.png) | ![Campaign simulator](images/app_simulator.png) |

The Streamlit app (`app.py`) lets a retention manager:
- **Score a customer:** enter a profile and get churn probability, risk band, the main drivers and suggested actions.
- **Simulate a campaign:** change the share targeted, offer cost, customer value and success rate, and see the net benefit update live.

You can also run it locally with `streamlit run app.py` (see below).

## 📂 Outputs

Running the notebook writes these files to `outputs/`:

| File | Contents |
|---|---|
| `customer_risk_scores.csv` | Churn probability and risk band (High / Medium / Low) for all 7,043 customers |
| `model_comparison.csv` | Cross-validated ROC-AUC for each model |
| `sensitivity_top20.csv` | Net benefit by offer cost and retention rate |
| `results_summary.csv` | All headline figures in one table |

## ▶️ How to run

```bash
git clone https://github.com/Abiyad-Islam/Telco-Customer-Churn-Prediction-Retention-Strategy.git
cd Telco-Customer-Churn-Prediction-Retention-Strategy
pip install -r requirements.txt
# place the Kaggle CSV in data/ (see data/README.md)

jupyter notebook telco_churn_analysis.ipynb   # full analysis
streamlit run app.py                          # interactive app
```

## ⚠️ Honest limitations

- Financial figures rely on illustrative assumptions and need validating with the business.
- The data is a single snapshot, with no usage, complaint or time-series history.
- Tenure, MonthlyCharges and TotalCharges are strongly correlated, so their individual coefficients should not be read on their own.
- The model shows association, not causation. **Next step:** A/B test the retention offer on the high-risk segment.

## 📁 Repository structure

```
Telco-Customer-Churn-Prediction-Retention-Strategy/
├── telco_churn_analysis.ipynb   # full analysis notebook
├── app.py                       # Streamlit app
├── data/                        # Telco Customer Churn CSV (download from Kaggle)
├── images/                      # charts and app screenshots
├── outputs/                     # risk scores and result tables (created by the notebook)
├── requirements.txt
├── LICENSE
└── README.md
```

## 👤 Author

**Abiyad Islam**, Master of Business Analytics, Macquarie University
[GitHub](https://github.com/Abiyad-Islam)

## 📄 License

Code released under the [Apache License 2.0](LICENSE). The dataset is IBM sample data distributed via Kaggle and remains subject to its original terms.
