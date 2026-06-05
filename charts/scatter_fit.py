import plotly.graph_objects as go
import pandas as pd
import numpy as np
from typing import Dict, Tuple, Optional

COLORS = {33: "#1f77b4", 45: "#ff7f0e"}


def create_scatter_fit_chart(
    fit_data: Dict[int, Dict],
    recommended_range: Optional[Tuple[float, float]],
    selected_range: Optional[Tuple[float, float]] = None
) -> go.Figure:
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

    if selected_range is not None:
        fig.add_vline(
            x=selected_range[0],
            line_dash="dash",
            line_color="rgba(100, 100, 100, 0.7)",
            line_width=2,
            annotation_text=f"左边界: {selected_range[0]:.2f}g",
            annotation_position="top"
        )
        fig.add_vline(
            x=selected_range[1],
            line_dash="dash",
            line_color="rgba(100, 100, 100, 0.7)",
            line_width=2,
            annotation_text=f"右边界: {selected_range[1]:.2f}g",
            annotation_position="top"
        )

        if recommended_range is not None:
            is_in_range = (selected_range[0] >= recommended_range[0] and
                           selected_range[1] <= recommended_range[1])
        else:
            is_in_range = False

        status_text = "在推荐带内" if is_in_range else "偏离推荐带"
        status_color = "rgba(34, 197, 94, 1)" if is_in_range else "rgba(249, 115, 22, 1)"
        status_bg = "rgba(34, 197, 94, 0.15)" if is_in_range else "rgba(249, 115, 22, 0.15)"

        fig.add_annotation(
            x=1,
            y=1,
            xref="paper",
            yref="paper",
            text=f"<b>{status_text}</b>",
            showarrow=False,
            font=dict(color=status_color, size=14),
            bgcolor=status_bg,
            bordercolor=status_color,
            borderwidth=1,
            borderpad=4,
            xanchor="right",
            yanchor="top"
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


def create_imbalance_heatmap(imbalance_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()

    if imbalance_df.empty:
        fig.update_layout(
            title="通道失衡热力图 (|ΔTHD| %)",
            xaxis_title="Tracking Force Bin (g)",
            yaxis_title="RPM",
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

    rpm_values = sorted(imbalance_df["rpm"].unique())
    force_bins = sorted(imbalance_df["force_bin"].unique())

    z_data = []
    for rpm in rpm_values:
        row = []
        for fb in force_bins:
            match = imbalance_df[(imbalance_df["rpm"] == rpm) & (imbalance_df["force_bin"] == fb)]
            if len(match) > 0:
                row.append(round(float(match["delta_thd_pct"].iloc[0]), 3))
            else:
                row.append(np.nan)
        z_data.append(row)

    hover_text = []
    for rpm in rpm_values:
        row = []
        for fb in force_bins:
            match = imbalance_df[(imbalance_df["rpm"] == rpm) & (imbalance_df["force_bin"] == fb)]
            if len(match) > 0:
                row.append(
                    f"RPM: {rpm}<br>"
                    f"Force Bin: {fb:.2f}g<br>"
                    f"L THD: {match['thd_L'].iloc[0]:.3f}%<br>"
                    f"R THD: {match['thd_R'].iloc[0]:.3f}%<br>"
                    f"ΔTHD: {match['delta_thd_pct'].iloc[0]:.3f}%<br>"
                    f"L 样本: {int(match['count_L'].iloc[0])}<br>"
                    f"R 样本: {int(match['count_R'].iloc[0])}"
                )
            else:
                row.append("无配对数据")
        hover_text.append(row)

    fig.add_trace(go.Heatmap(
        z=z_data,
        x=[f"{fb:.2f}" for fb in force_bins],
        y=[str(r) for r in rpm_values],
        hovertemplate="%{text}<extra></extra>",
        text=hover_text,
        colorscale="Reds",
        colorbar=dict(title="|ΔTHD| (%)"),
        zmid=0,
        zmin=0,
        showscale=True
    ))

    fig.update_layout(
        title="通道失衡热力图 (|ΔTHD| %)",
        xaxis_title="Tracking Force Bin (g)",
        yaxis_title="RPM",
        template="plotly_white",
        height=450
    )

    return fig


def create_lr_comparison_scatter(df: pd.DataFrame, rpm: int, force_bin: float) -> go.Figure:
    fig = go.Figure()

    if df.empty:
        fig.update_layout(
            title=f"L/R 对比 - {rpm} RPM, {force_bin:.2f}g Bin",
            xaxis_title="Tracking Force (g)",
            yaxis_title="THD (%)",
            template="plotly_white",
            height=350,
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

    bin_width = 0.05
    bin_min = force_bin
    bin_max = force_bin + bin_width

    bin_data = df[(df["tracking_force_g"] >= bin_min) &
                  (df["tracking_force_g"] < bin_max) &
                  (df["rpm"] == rpm)]

    channel_colors = {"L": "#1f77b4", "R": "#ff7f0e"}

    for channel in ["L", "R"]:
        ch_data = bin_data[bin_data["channel"] == channel]
        if len(ch_data) > 0:
            fig.add_trace(go.Scatter(
                x=ch_data["tracking_force_g"],
                y=ch_data["thd_pct"],
                mode="markers",
                name=f"通道 {channel}",
                marker=dict(color=channel_colors[channel], size=8, opacity=0.8),
                hovertemplate="Force: %{x:.2f}g<br>THD: %{y:.3f}%<extra></extra>"
            ))

    if len(bin_data) > 0:
        for channel in ["L", "R"]:
            ch_data = bin_data[bin_data["channel"] == channel]
            if len(ch_data) > 0:
                median_thd = ch_data["thd_pct"].median()
                fig.add_hline(
                    y=median_thd,
                    line_dash="dash",
                    line_color=channel_colors[channel],
                    annotation_text=f"{channel} 中位: {median_thd:.3f}%",
                    annotation_position="right"
                )

    fig.update_layout(
        title=f"L/R 对比 - {rpm} RPM, {force_bin:.2f}g Bin (中位线)",
        xaxis_title="Tracking Force (g)",
        yaxis_title="THD (%)",
        hovermode="closest",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        template="plotly_white",
        height=350
    )

    return fig
