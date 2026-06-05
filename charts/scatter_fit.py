import plotly.graph_objects as go
import pandas as pd
from typing import Dict, Tuple

COLORS = {33: "#1f77b4", 45: "#ff7f0e"}


def create_scatter_fit_chart(fit_data: Dict[int, Dict], recommended_range: Tuple[float, float]) -> go.Figure:
    fig = go.Figure()

    if not fit_data:
        fig.update_layout(
            title="Tracking Force vs THD (按 RPM 分组)",
            xaxis_title="Tracking Force (g)",
            yaxis_title="THD (%)",
            template="plotly_white",
            height=550,
            annotations=[dict(
                text="无数据",
                showarrow=False,
                xref="paper",
                yref="paper",
                x=0.5,
                y=0.5,
                font=dict(size=20)
            )]
        )
        return fig

    for rpm, data in fit_data.items():
        fig.add_trace(go.Scatter(
            x=data["x"],
            y=data["y"],
            mode="markers",
            name=f"{rpm} RPM 散点",
            marker=dict(color=COLORS[rpm], size=6, opacity=0.7),
            hovertemplate="Force: %{x:.2f}g<br>THD: %{y:.3f}%<extra></extra>"
        ))

        fig.add_trace(go.Scatter(
            x=data["x_fit"],
            y=data["y_fit"],
            mode="lines",
            name=f"{rpm} RPM 二次拟合",
            line=dict(color=COLORS[rpm], width=3),
            hovertemplate="Force: %{x:.2f}g<br>THD (fit): %{y:.3f}%<extra></extra>"
        ))

        fig.add_trace(go.Scatter(
            x=[data["optimal_force"]],
            y=[data["min_thd"]],
            mode="markers",
            name=f"{rpm} RPM 最优力",
            marker=dict(color=COLORS[rpm], size=12, symbol="star", line=dict(color="black", width=1)),
            hovertemplate=f"{rpm} RPM 最优<br>Force: %{{x:.2f}}g<br>THD: {data['min_thd']:.3f}%<extra></extra>"
        ))

    if recommended_range is not None:
        fig.add_vrect(
            x0=recommended_range[0],
            x1=recommended_range[1],
            fillcolor="rgba(34, 197, 94, 0.2)",
            layer="below",
            line_width=0,
            annotation_text="推荐区间",
            annotation_position="top left"
        )

    fig.update_layout(
        title="Tracking Force vs THD (按 RPM 分组)",
        xaxis_title="Tracking Force (g)",
        yaxis_title="THD (%)",
        hovermode="closest",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        template="plotly_white",
        height=550
    )

    return fig


def create_boxplot_chart(df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()

    if df.empty:
        fig.update_layout(
            title="L/R 通道 THD 对比 (箱线图)",
            xaxis_title="RPM",
            yaxis_title="THD (%)",
            template="plotly_white",
            height=450,
            annotations=[dict(
                text="无数据",
                showarrow=False,
                xref="paper",
                yref="paper",
                x=0.5,
                y=0.5,
                font=dict(size=20)
            )]
        )
        return fig

    for channel in ["L", "R"]:
        channel_data = df[df["channel"] == channel]
        fig.add_trace(go.Box(
            y=channel_data["thd_pct"],
            x=channel_data["rpm"],
            name=f"通道 {channel}",
            boxmean=True,
            hovertemplate="RPM: %{x}<br>THD: %{y:.3f}%<extra></extra>"
        ))

    fig.update_layout(
        title="L/R 通道 THD 对比 (箱线图)",
        xaxis_title="RPM",
        yaxis_title="THD (%)",
        boxmode="group",
        template="plotly_white",
        height=450
    )

    return fig
