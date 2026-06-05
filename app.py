import streamlit as st
import pandas as pd
import io
import numpy as np
from data_loader import load_raw_data, filter_wow_flutter, filter_force_range, get_force_range, WOW_FLUTTER_THRESHOLD
from metrics.thd_fit import (
    get_fit_by_rpm,
    compute_recommended_range,
    compute_channel_imbalance,
    get_imbalanced_sessions,
    add_channel_delta_column
)
from charts.scatter_fit import (
    create_scatter_fit_chart,
    create_boxplot_chart,
    create_imbalance_heatmap,
    create_lr_comparison_scatter
)

st.set_page_config(
    page_title="黑胶唱针压与 THD 关联分析",
    page_icon="🎵",
    layout="wide"
)

st.title("🎵 黑胶唱针压与沟槽失真 THD 关联分析看板")
st.markdown("---")

raw_df = load_raw_data()
clean_df, wf_removed = filter_wow_flutter(raw_df)

force_min, force_max = get_force_range(clean_df)

if clean_df.empty:
    force_min, force_max = 0.0, 1.0

imbalance_df = compute_channel_imbalance(clean_df)

with st.sidebar:
    st.header("⚙️ 筛选控制")

    selected_range = st.slider(
        "Tracking Force 区间 (g)",
        min_value=float(force_min),
        max_value=float(force_max),
        value=(float(force_min), float(force_max)),
        step=0.05,
        format="%.2f",
        disabled=clean_df.empty
    )

    only_imbalanced = st.checkbox(
        "仅失衡 (>0.15%)",
        value=False,
        help="仅显示通道失衡 ΔTHD > 0.15% 的 bin 内数据"
    )

    st.info(
        f"已剔除 wow & flutter > {WOW_FLUTTER_THRESHOLD}% 的数据：**{wf_removed}** 行"
    )

    recommended_range = compute_recommended_range(clean_df)

    st.markdown("---")
    st.subheader("🎯 推荐 Tracking Force 区间")
    if recommended_range is not None:
        st.success(
            f"**{recommended_range[0]:.2f}g ~ {recommended_range[1]:.2f}g**\n\n"
            f"*(各组 THD 最小 force ± 0.1g 的交集)*"
        )
    else:
        st.warning("**无共同推荐区间**\n\n*(各组 THD 最小 force ± 0.1g 无交集)*")

    fit_data = get_fit_by_rpm(clean_df)
    st.markdown("---")
    st.subheader("📊 各组最优值")
    if fit_data:
        for rpm, data in fit_data.items():
            st.markdown(
                f"**{rpm} RPM**: {data['optimal_force']:.2f}g "
                f"(THD {data['min_thd']:.3f}%)"
            )
    else:
        st.markdown("**—**")

filtered_df = filter_force_range(clean_df, selected_range[0], selected_range[1])

if only_imbalanced and not imbalance_df.empty:
    filtered_df = get_imbalanced_sessions(filtered_df, imbalance_df, threshold=0.15)

col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("总行数", len(raw_df))
with col2:
    st.metric("有效行数", len(filtered_df))
with col3:
    st.metric("筛选力区间", f"{selected_range[0]:.2f}–{selected_range[1]:.2f}g")
with col4:
    if len(filtered_df) > 0:
        st.metric("平均 THD", f"{filtered_df['thd_pct'].mean():.3f}%")
    else:
        st.metric("平均 THD", "—")

if only_imbalanced:
    imbalance_count = len(imbalance_df[imbalance_df["delta_thd_pct"] > 0.15]) if not imbalance_df.empty else 0
    st.info(f"🔍 失衡筛选：共 **{imbalance_count}** 个 bin 存在 ΔTHD > 0.15%，当前视图保留 **{len(filtered_df)}** 行匹配数据")

st.markdown("---")

tab1, tab2, tab3, tab4 = st.tabs([
    "📈 Tracking Force vs THD",
    "📦 L/R 通道对比",
    "📋 数据明细",
    "⚖️ 通道失衡"
])

with tab1:
    fit_data_filtered = get_fit_by_rpm(filtered_df)
    scatter_fig = create_scatter_fit_chart(fit_data_filtered, recommended_range, selected_range)
    st.plotly_chart(scatter_fig, use_container_width=True)

with tab2:
    box_fig = create_boxplot_chart(filtered_df)
    st.plotly_chart(box_fig, use_container_width=True)

with tab3:
    display_df = filtered_df.copy()
    if len(display_df) > 0:
        display_df = display_df.replace({np.nan: None})
    st.dataframe(display_df, use_container_width=True, height=400)

    export_df = add_channel_delta_column(filtered_df)
    csv_buffer = io.BytesIO()
    export_df.to_csv(csv_buffer, index=False, encoding="utf-8-sig")
    csv_bytes = csv_buffer.getvalue()

    st.download_button(
        label="📥 导出筛选后 CSV",
        data=csv_bytes,
        file_name="filtered_stylus_data.csv",
        mime="text/csv"
    )

with tab4:
    st.subheader("通道失衡分析")
    st.markdown("按 rpm + 0.05g force bin 配对 L/R 通道，计算中位 THD 绝对差值")

    heatmap_fig = create_imbalance_heatmap(imbalance_df)
    heatmap_fig.update_layout(height=420)

    selected_bin = None

    try:
        selection = st.plotly_chart(heatmap_fig, use_container_width=True, on_select="rerun", key="imbalance_heatmap")
        if selection and hasattr(selection, 'selection') and selection.selection and len(selection.selection) > 0:
            sel = selection.selection[0]
            if 'x' in sel and 'y' in sel and len(sel['x']) > 0 and len(sel['y']) > 0:
                x_idx = sel['x'][0]
                y_idx = sel['y'][0]
                if not imbalance_df.empty:
                    force_bins = sorted(imbalance_df["force_bin"].unique())
                    rpm_values = sorted(imbalance_df["rpm"].unique())
                    if x_idx < len(force_bins) and y_idx < len(rpm_values):
                        selected_bin = (int(rpm_values[y_idx]), float(force_bins[x_idx]))
    except Exception:
        st.plotly_chart(heatmap_fig, use_container_width=True)

    st.markdown("### 选择 bin 查看 L/R 对比")

    if not imbalance_df.empty:
        bin_options = []
        for _, row in imbalance_df.iterrows():
            label = f"{int(row['rpm'])} RPM | {row['force_bin']:.2f}g Bin | ΔTHD: {row['delta_thd_pct']:.3f}%"
            value = (int(row['rpm']), float(row['force_bin']))
            bin_options.append((label, value))
        bin_options.sort(key=lambda x: (-x[1][0], x[1][1]))

        if selected_bin is None:
            selected_bin = bin_options[0][1] if bin_options else None

        option_labels = [opt[0] for opt in bin_options]
        option_values = [opt[1] for opt in bin_options]

        if selected_bin in option_values:
            default_idx = option_values.index(selected_bin)
        else:
            default_idx = 0

        selected_bin = st.selectbox(
            "选择 bin (RPM + Force Bin)",
            options=option_values,
            format_func=lambda v: next((l for l, val in bin_options if val == v), str(v)),
            index=default_idx,
            key="bin_selector"
        )

        if selected_bin:
            selected_rpm, selected_fb = selected_bin
            comparison_fig = create_lr_comparison_scatter(clean_df, selected_rpm, selected_fb)
            st.plotly_chart(comparison_fig, use_container_width=True)

            bin_info = imbalance_df[
                (imbalance_df["rpm"] == selected_rpm) &
                (imbalance_df["force_bin"] == selected_fb)
            ]
            if len(bin_info) > 0:
                row = bin_info.iloc[0]
                col_a, col_b, col_c = st.columns(3)
                with col_a:
                    st.metric("L 通道中位 THD", f"{row['thd_L']:.3f}%")
                with col_b:
                    st.metric("R 通道中位 THD", f"{row['thd_R']:.3f}%")
                with col_c:
                    delta_val = row['delta_thd_pct']
                    delta_color = "normal" if delta_val <= 0.15 else "inverse"
                    st.metric("|ΔTHD|", f"{delta_val:.3f}%", delta_color=delta_color)

                st.markdown(f"样本数：L={int(row['count_L'])}, R={int(row['count_R'])}")
    else:
        st.info("暂无可用的通道失衡数据（L/R 无配对 bin）")

st.markdown("---")
st.caption("© 黑胶音质分析系统 | Tracking Force & THD Analysis Dashboard")
