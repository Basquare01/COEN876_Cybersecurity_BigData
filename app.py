
import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
REPORTS = BASE_DIR / "reports"

st.set_page_config(
    page_title="Cybersecurity Big Data Analytics",
    page_icon="🛡️",
    layout="wide"
)

st.title("🛡️ Cybersecurity Big Data Analytics Dashboard")
st.caption(
    "COEN876 | CSE-CIC-IDS2018 | Distributed Processing "
    "and Machine Learning Evaluation"
)


@st.cache_data
def load_reports():
    with open(REPORTS / "model_comparison.json") as f:
        comparison = pd.DataFrame(json.load(f))

    with open(REPORTS / "per_class_metrics.json") as f:
        class_metrics = json.load(f)

    confusion = pd.read_csv(
        REPORTS / "confusion_matrix_random_forest.csv",
        index_col=0
    )

    return comparison, class_metrics, confusion


try:
    comparison, class_metrics, confusion = load_reports()
except Exception as error:
    st.error(f"Could not load project reports: {error}")
    st.stop()


# Dataset information
st.header("Dataset Overview")

c1, c2, c3, c4 = st.columns(4)

c1.metric("Final Dataset Records", "16,219,729")
c2.metric("Original Dataset Size", "≈ 6.5 GB")
c3.metric("Traffic Classes", "15")
c4.metric("Numeric Predictors", "78")

st.divider()

# Model comparison
st.header("Machine Learning Model Evaluation")

metric_columns = st.columns(3)

best_model = comparison.loc[
    comparison["macro_f1"].idxmax()
]

metric_columns[0].metric(
    "Best Model",
    best_model["model"]
)

metric_columns[1].metric(
    "Best Macro F1",
    f"{best_model['macro_f1']:.2%}"
)

metric_columns[2].metric(
    "Highest Accuracy",
    f"{comparison['accuracy'].max():.2%}"
)

comparison_display = comparison.copy()

for column in [
    "accuracy", "macro_precision", "macro_recall", "macro_f1"
]:
    comparison_display[column] = (
        comparison_display[column] * 100
    ).round(2)

st.subheader("Model Performance Comparison")

st.dataframe(
    comparison_display.rename(columns={
        "model": "Model",
        "accuracy": "Accuracy (%)",
        "macro_precision": "Macro Precision (%)",
        "macro_recall": "Macro Recall (%)",
        "macro_f1": "Macro F1 (%)",
        "training_records": "Training Records",
        "testing_records": "Testing Records"
    }),
    use_container_width=True,
    hide_index=True
)

performance = comparison.melt(
    id_vars="model",
    value_vars=[
        "accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1"
    ],
    var_name="Metric",
    value_name="Score"
)

performance["Score"] *= 100

fig = px.bar(
    performance,
    x="model",
    y="Score",
    color="Metric",
    barmode="group",
    title="Comparison of Classification Performance",
    labels={
        "model": "Classification Model",
        "Score": "Score (%)"
    }
)

fig.update_layout(yaxis_range=[0, 105])
st.plotly_chart(fig, use_container_width=True)

st.divider()

# Class-level evaluation
st.header("Class-Level Performance Analysis")

model_choice = st.selectbox(
    "Select classification model",
    list(class_metrics.keys()),
    index=list(class_metrics.keys()).index("Random Forest")
)

class_df = pd.DataFrame(class_metrics[model_choice])

class_df_display = class_df.copy()

for column in ["precision", "recall", "f1_score"]:
    class_df_display[column] *= 100

st.dataframe(
    class_df_display.rename(columns={
        "class": "Traffic Class",
        "precision": "Precision (%)",
        "recall": "Recall (%)",
        "f1_score": "F1-score (%)",
        "support": "Test Support"
    }).round(2),
    use_container_width=True,
    hide_index=True
)

fig_class = px.bar(
    class_df,
    x="class",
    y="f1_score",
    color="f1_score",
    title=f"Per-Class F1-score: {model_choice}",
    labels={
        "class": "Traffic Class",
        "f1_score": "F1-score"
    }
)

fig_class.update_layout(
    xaxis_tickangle=-45,
    yaxis_range=[0, 1.05]
)

st.plotly_chart(fig_class, use_container_width=True)

st.divider()

# Confusion matrix
st.header("Random Forest Confusion Matrix")

st.caption(
    "Rows represent actual traffic classes; columns represent "
    "predicted traffic classes."
)

fig_cm = go.Figure(
    data=go.Heatmap(
        z=confusion.values,
        x=confusion.columns.tolist(),
        y=confusion.index.tolist(),
        colorscale="Blues",
        hoverongaps=False,
        hovertemplate=(
            "Actual: %{y}<br>"
            "Predicted: %{x}<br>"
            "Records: %{z}<extra></extra>"
        )
    )
)

fig_cm.update_layout(
    height=750,
    xaxis_title="Predicted Class",
    yaxis_title="Actual Class"
)

st.plotly_chart(fig_cm, use_container_width=True)

with st.expander("View confusion matrix data"):
    st.dataframe(confusion, use_container_width=True)

st.divider()

# Data quality summary
st.header("Data Quality and Preparation")

q1, q2, q3, q4 = st.columns(4)

q1.metric("Null Values", "0")
q2.metric("NaN Values Detected", "59,721")
q3.metric("Infinite Values Detected", "131,799")
q4.metric("Conflicting Records Excluded", "13,214")

st.info(
    "Non-finite values in Flow Byts/s and Flow Pkts/s were "
    "treated during preprocessing. A zero-duration indicator "
    "was retained. Exact feature groups with conflicting labels "
    "were excluded from supervised modelling."
)

st.divider()

st.subheader("Experimental Configuration")

st.write("""
- Processing framework: Apache Spark / PySpark
- Dataset: CSE-CIC-IDS2018
- Training sample: 311,456 records
- Testing sample: 52,966 records
- Train/test strategy: seeded random split
- Classification algorithms: Decision Tree, Random Forest
  and Logistic Regression
- Evaluation: Accuracy, Macro Precision, Macro Recall and Macro F1
""")

st.caption(
    "COEN876 Big Data Analytics Project | Cybersecurity Analytics"
)
