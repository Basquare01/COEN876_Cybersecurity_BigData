# COEN876 Big Data Analytics: Cybersecurity Intrusion Detection

## Project Overview
An end-to-end Big Data analytics project using the CSE-CIC-IDS2018 dataset to investigate network intrusion detection through large-scale data processing and machine learning.

## Technologies
- Python 3.12
- Apache Spark / PySpark 3.5.8
- Spark MLlib
- Apache Parquet
- Streamlit 1.68.0
- Plotly 7.2.0
- Java 17

Spark was executed in local mode (`local[2]`), not a multi-node cluster.

## Dataset
The original dataset contains approximately 6.5 GB across ten CSV files.

The final cleaned modelling dataset contains:
- 16,219,729 records
- 15 classification categories
- 78 numeric predictors used for modelling

The raw and processed datasets are excluded from this repository because of their size.

## Machine Learning Results

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 |
|---|---:|---:|---:|---:|
| Decision Tree | 88.84% | 78.16% | 75.03% | 75.44% |
| Random Forest | 88.18% | 93.08% | 81.06% | 83.67% |
| Logistic Regression | 77.78% | 64.40% | 63.27% | 63.07% |

Evaluation used a seeded random split and class-based sampling. The test sample does not represent natural traffic prevalence, and the random split does not establish generalization to unseen capture days.

## Scalability Experiment

A Spark aggregation workload was evaluated at three data sizes, with three trials per size.

| Dataset Size | Records | Median Execution Time |
|---|---:|---:|
| 25% | 4,058,668 | 0.527 seconds |
| 50% | 8,111,478 | 0.741 seconds |
| 100% | 16,219,729 | 1.495 seconds |

These results represent local execution, not multi-node cluster scaling.

## Pipeline
1. Dataset acquisition
2. PySpark ingestion and schema normalization
3. Data quality assessment and cleaning
4. Parquet storage
5. Spark processing and feature preparation
6. MLlib model training and evaluation
7. Scalability experiments
8. Interactive dashboard visualization

## Repository Structure
- `app.py`: Interactive dashboard
- `processing/`: Data preparation, audit, modelling and scalability scripts
- `models/`: Saved Spark models
- `reports/`: Evaluation and scalability outputs
- `requirements.txt`: Python dependencies

## Installation

Python 3.12 and Java 17 are required.

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Run Dashboard

```bash
streamlit run app.py
```

The dashboard reads generated reports from the `reports/` directory.

## Limitations
- Spark was run in local mode, not a multi-node cluster.
- Model evaluation used a seeded random split rather than capture-day holdout.
- Rare attack classes have limited evaluation support.
- The test sample differs from the natural class distribution.
- This is an offline analytics experiment, not a production real-time intrusion detection deployment.
