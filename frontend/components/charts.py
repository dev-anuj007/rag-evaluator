"""Reusable Plotly chart helpers for evaluation results."""

from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def metrics_radar(metrics: dict[str, float | None], title: str = "RAGAS Metrics") -> go.Figure:
    labels = [k for k, v in metrics.items() if v is not None]
    values = [v for v in metrics.values() if v is not None]

    fig = go.Figure(
        go.Scatterpolar(
            r=values + [values[0]],
            theta=labels + [labels[0]],
            fill="toself",
            name=title,
        )
    )
    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
        title=title,
        showlegend=False,
    )
    return fig


def comparison_bar(rows: list[dict], metric: str = "average_score") -> go.Figure:
    df = pd.DataFrame(rows)
    if df.empty:
        return go.Figure()

    fig = px.bar(
        df,
        x="pipeline_name",
        y=metric,
        color="pipeline_name",
        text=metric,
        title=f"Pipeline comparison — {metric}",
        labels={"pipeline_name": "Pipeline", metric: metric.replace("_", " ").title()},
    )
    fig.update_traces(texttemplate="%{text:.3f}", textposition="outside")
    fig.update_layout(showlegend=False, yaxis_range=[0, 1.05])
    return fig


def metrics_heatmap(rows: list[dict]) -> go.Figure:
    metric_keys = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]
    pipelines = [r["pipeline_name"] for r in rows]
    z = [[r["metrics"].get(m) or 0 for m in metric_keys] for r in rows]

    fig = go.Figure(
        go.Heatmap(
            z=z,
            x=metric_keys,
            y=pipelines,
            colorscale="RdYlGn",
            zmin=0,
            zmax=1,
            text=[[f"{v:.2f}" for v in row] for row in z],
            texttemplate="%{text}",
        )
    )
    fig.update_layout(title="Metrics Heatmap", xaxis_title="Metric", yaxis_title="Pipeline")
    return fig


def latency_chart(runs: list[dict]) -> go.Figure:
    df = pd.DataFrame(runs)[["id", "latency_ms", "pipeline_config_id"]].copy()
    df["latency_s"] = df["latency_ms"] / 1000
    fig = px.bar(df, x="id", y="latency_s", title="Run Latency (seconds)", labels={"id": "Run ID", "latency_s": "Seconds"})
    fig.update_layout(xaxis_tickangle=-45)
    return fig
