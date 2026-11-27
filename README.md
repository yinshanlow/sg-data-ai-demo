# RetailPulse: Customer Intelligence PoC

## At a glance

An end-to-end data and AI proof-of-concept for a fictional Southeast Asian retailer.
Synthetic data flows through a pandas or PySpark ETL into a Random Forest churn model,
and the results land in a Streamlit dashboard you can present live.

| | |
|---|---|
| **Data** | 6,000 synthetic customers, 42,000 transactions (Jul 2025 to Jul 2026), 4 countries |
| **Model** | Random Forest churn classifier, trained on 4,776 customers, tested on 1,194 |
| **Accuracy** | 74.5% |
| **ROC-AUC** | 0.78 |
| **Churn rate in data** | 20.9% (churn = no purchase in 90 days) |
| **Top churn drivers** | `frequency`, `categories_purchased`, `monetary_sgd` |
| **Stack** | Python, pandas, PySpark, scikit-learn, Streamlit, Plotly |

```bash
git clone https://github.com/yinshanlow/sg-data-ai-demo.git
cd sg-data-ai-demo
pip install -r requirements.txt

python data/generate_data.py                  # generates raw/customers.csv, raw/transactions.csv
python etl/transform_pandas_quickstart.py      # builds the RFM feature table
python ml/train_churn_model.py                 # trains the churn model, scores all customers
streamlit run dashboard/app.py                 # opens the dashboard in your browser
```

The generated CSVs and model metrics are committed, so you can also skip straight to
`streamlit run dashboard/app.py` after installing.

---

## The business problem

> RetailPulse is a fictional e-commerce retailer selling across Singapore,
> Malaysia, Indonesia, and Thailand through online and in-store channels.
> Leadership wants to know: **which customers are at risk of churning, and
> where is revenue actually concentrated**, so the growth team can prioritise
> retention spend instead of guessing.

All data is synthetic (see `data/generate_data.py`). No real customer data is used.

**Why I built it:** Data and AI presales / solutions engineering roles ask for the same
core skills: SQL and Python, a modern data platform (Spark/Databricks), ML fundamentals,
and the ability to build a PoC and present it to business and technical audiences.
This repo is that PoC, scoped the way a presales engineer would deliver a first client demo.

---

## Architecture

```mermaid
flowchart LR
    A["generate_data.py<br/>synthetic customers + transactions"] --> B[("data/raw/*.csv")]
    B --> C{ETL layer}
    C -->|quick start| D[transform_pandas_quickstart.py]
    C -->|production-equivalent| E[transform_pyspark.py]
    D --> F[(customer_features.csv)]
    E --> F
    F --> G["train_churn_model.py<br/>Random Forest"]
    G --> H[("customer_scored.csv<br/>+ churn_probability")]
    H --> I["dashboard/app.py<br/>Streamlit"]
```

Both ETL paths produce the **same output schema** on purpose:

- **`transform_pandas_quickstart.py`**: runs in seconds with zero setup. Good for a quick local demo.
- **`transform_pyspark.py`**: the one to talk through in an interview. Same RFM logic, written as a Spark job the way a client's data platform team (Databricks/EMR) would expect.

### Production-equivalent path

```bash
# Requires Java 8/11/17 + pyspark installed, or run this on Databricks
# Community Edition (free) by uploading data/raw/*.csv to a Volume.
python etl/transform_pyspark.py
```

This writes a **partitioned Parquet** feature table instead of a flat CSV, which is
closer to what you would hand off to a client's analytics team.

---

## Results

### Where the revenue is

![Revenue by country: Singapore S$2.17M (35%), Malaysia S$1.79M (29%), Indonesia S$1.27M (21%), Thailand S$0.88M (14%)](docs/figures/revenue_by_country.png)

*S$6.11M total across 42,000 transactions. Singapore and Malaysia together bring in
nearly two thirds of revenue. Online is S$3.80M of the total, in-store S$2.30M.*

### Who is at risk

Every customer gets a `churn_probability`, bucketed into risk bands
(Low below 0.33, Medium 0.33 to 0.66, High above 0.66).

```mermaid
pie showData
    title "Customers by churn-risk band (6,000 scored)"
    "Low" : 2668
    "Medium" : 2263
    "High" : 1069
```

![Histogram of predicted churn probability for all 6,000 customers, with band cut-offs at 0.33 and 0.66](docs/figures/churn_probability_distribution.png)

*Predicted churn probability for all 6,000 customers (median 0.38). 1,069 customers
(18%) fall in the High band, the shortlist for retention spend.*

### What drives churn

![Feature importance: frequency 0.333, categories_purchased 0.196, monetary_sgd 0.170, avg_basket_sgd 0.094, tenure_days 0.064](docs/figures/feature_importance.png)

*How often a customer buys (`frequency`, 0.333) and how many categories they buy from
(`categories_purchased`, 0.196) matter more than how much they spend (`monetary_sgd`, 0.170).
Country and age group barely register.*

Charts are generated from the committed data by `python docs/make_figures.py`
(needs only pandas and matplotlib).

---

## The leakage bug (and the fix)

Churn is defined as *"no purchase in 90 days, having purchased before."*

```mermaid
flowchart LR
    A["v1 features include recency_days"] --> B["100% accuracy"]
    B --> C{"Too good to be true?"}
    C -->|"label = recency_days > 90"| D["Leakage: model re-learns the threshold"]
    D --> E["v2: drop recency_days,<br/>add tenure_days"]
    E --> F["74.5% accuracy / 0.78 ROC-AUC"]
```

- **The bug:** the first version used `recency_days` as a feature and scored **100% accuracy**.
  The label is literally a threshold on `recency_days`, so the model was re-learning the
  threshold, not predicting anything.
- **The fix:** `recency_days` was removed from the model's features (it still appears on
  the dashboard as a business metric) and `tenure_days` (signup age) was added instead.
- **The result:** a believable **74.5% accuracy / 0.78 ROC-AUC**, with `frequency` and
  `categories_purchased` as the top real churn drivers.

This makes a better interview story than a clean build: it shows I can catch and reason
about a leakage bug, not just run `.fit()`.

---

## What's in each layer

| Layer | File | What it demonstrates |
|---|---|---|
| Data generation | `data/generate_data.py` | Realistic synthetic dataset design (segment-weighted purchase behaviour, category price ranges) |
| ETL | `etl/transform_pyspark.py`, `etl/transform_pandas_quickstart.py` | RFM feature engineering, data-quality handling, PySpark window functions |
| ML | `ml/train_churn_model.py` | Supervised classification, feature importance, **deliberate data-leakage avoidance** |
| Dashboard | `dashboard/app.py` | KPI reporting, filterable charts, per-customer drill-down; ready for a live demo |
| Figures | `docs/make_figures.py` | Reproducible README charts from the committed data |

### Skills demonstrated

| Core competency | Where it's shown |
|---|---|
| SQL, Python for statistical programming, data visualisation, machine learning | `ml/train_churn_model.py`, `dashboard/app.py` |
| Modern data/AI platforms (Databricks, Snowflake) | `etl/transform_pyspark.py` |
| Building PoCs and presenting to business and technical audiences | `dashboard/app.py` + the demo script below |
| AI/ML and data-analytics-platform depth | Feature engineering, churn model, leakage fix write-up |

---

## Demo script (talking points)

1. **Open with the business problem, not the tech:** *"RetailPulse doesn't know who's about to churn, so retention spend is a guess."*
2. **Ground it in revenue:** show the KPI row, filter by country, show the revenue chart.
3. **Move to churn:** explain the risk bands, then the feature-importance chart: *"frequency and category breadth matter more than how much they've spent."*
4. **Make it concrete:** pull up one customer live in the lookup tool.
5. **"How would this differ for a real client?"** Talk about the leakage fix, the data-quality and governance steps you'd add (see comments in `etl/transform_pyspark.py`), and validating the 90-day churn definition against the client's own business rules.

---

## Possible extensions

- **GenAI layer:** a RAG chatbot that answers "why is customer X flagged as high risk?"
  in plain language over this same dataset.
- **Deploy the dashboard** (Streamlit Community Cloud is free) so it's a live link, not just a repo.
- **A second ML task** (e.g. next-purchase category prediction) to show breadth beyond churn.

---

## Disclaimer

All data in this repository is synthetically generated for demonstration
purposes. No real customer, transaction, or company data is used.
