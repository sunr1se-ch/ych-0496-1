import streamlit as st
import pandas as pd
import io
from data_loader import load_raw_data, filter_wow_flutter, filter_force_range, get_force_range, WOW_FLUTTER_THRESHOLD
from metrics.thd_fit import get_fit_by_rpm, compute_recommended_range
from charts.scatter_fit import create_scatter_fit_chart, create_boxplot_chart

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

st.markdown("---")

tab1, tab2, tab3 = st.tabs(["📈 Tracking Force vs THD", "📦 L/R 通道对比", "📋 数据明细"])

with tab1:
    fit_data_filtered = get_fit_by_rpm(filtered_df)
    scatter_fig = create_scatter_fit_chart(fit_data_filtered, recommended_range)
    st.plotly_chart(scatter_fig, use_container_width=True)

with tab2:
    box_fig = create_boxplot_chart(filtered_df)
    st.plotly_chart(box_fig, use_container_width=True)

with tab3:
    st.dataframe(filtered_df, use_container_width=True, height=400)

    csv_buffer = io.BytesIO()
    filtered_df.to_csv(csv_buffer, index=False, encoding="utf-8-sig")
    csv_bytes = csv_buffer.getvalue()

    st.download_button(
        label="📥 导出筛选后 CSV",
        data=csv_bytes,
        file_name="filtered_stylus_data.csv",
        mime="text/csv"
    )

st.markdown("---")
st.caption("© 黑胶音质分析系统 | Tracking Force & THD Analysis Dashboard")
