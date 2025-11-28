

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

# ---------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------
# I configure the Streamlit page (title, layout, sidebar state)
st.set_page_config(
    page_title="BDSS Dashboard",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------------------------------------------------------------
# Global UI styling (white main background, colourful, aligned)
# ---------------------------------------------------------------------
# I inject custom CSS to style the app with a white canvas and colourful gradients
st.markdown(
    """
    <style>
    /* I center the main content in a white rounded card */
    .block-container {
        max-width: 1200px;
        padding-top: 1.5rem;
        padding-bottom: 3rem;
        margin: 0 auto;
        background-color: #ffffff;
        border-radius: 20px;
        box-shadow: 0 18px 45px rgba(15,23,42,0.15);
    }

    /* I style the outer app background with a soft gradient */
    .stApp {
        background: radial-gradient(circle at top, #e0f2fe 0%, #f9fafb 40%, #eef2ff 100%);
        color: #111827;
    }

    /* I style the sidebar with a dark gradient */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f172a 0%, #020617 80%);
        color: #e5e7eb;
    }
    section[data-testid="stSidebar"] * {
        color: #e5e7eb !important;
    }

    /* I style the main title */
    h1 {
        text-align: center;
        font-weight: 900;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        background: linear-gradient(90deg, #2563eb, #ec4899);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.4rem;
    }

    /* I style the subtitle below the main title */
    .bdss-subtitle {
        text-align: center;
        font-size: 15px;
        color: #4b5563;
        margin-bottom: 0.4rem;
    }

    /* I design colourful KPI cards */
    .kpi {
        border-radius: 18px;
        padding: 16px 18px;
        color: #f9fafb;
        box-shadow: 0 10px 30px rgba(15,23,42,0.25);
        display: block;
        text-align: left;
        border: 1px solid rgba(148,163,184,0.45);
    }
    .kpi h3 { 
        margin: 0; 
        font-size: 12px; 
        opacity:0.95; 
        text-transform: uppercase;
        letter-spacing: 0.16em;
    }
    .kpi p { 
        margin: 8px 0 0 0; 
        font-size: 26px; 
        font-weight: 800; 
    }
    .bg-blue {
        background: linear-gradient(135deg,#2563eb,#22c1c3);
    }
    .bg-green {
        background: linear-gradient(135deg,#16a34a,#a3e635);
    }
    .bg-orange {
        background: linear-gradient(135deg,#f97316,#facc15);
        color:#111827;
    }
    .bg-purple {
        background: linear-gradient(135deg,#8b5cf6,#ec4899);
    }

    /* I define a reusable style for section titles */
    .section-title { 
        font-weight:700; 
        font-size:15px; 
        margin-bottom:6px; 
        color:#111827;
        text-transform: uppercase;
        letter-spacing: 0.10em;
    }

    .small-note { 
        color: #6b7280; 
        font-size: 12px; 
        text-align: center;
        display: block;
        margin-bottom: 0.8rem;
    }

    /* I design a card for the download area */
    .download-card {
        background: linear-gradient(135deg,#eef2ff,#e0f2fe);
        border-radius: 18px;
        padding: 18px 22px;
        box-shadow: 0 10px 25px rgba(148,163,184,0.45);
        border: 1px solid rgba(129,140,248,0.5);
    }
    .download-title {
        text-align: center;
        font-weight: 700;
        font-size: 15px;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        margin-bottom: 0.75rem;
        color: #1f2937;
    }

    /* I round and bold the primary buttons */
    button[kind="primary"] {
        border-radius: 999px !important;
        font-weight: 600 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------
# Helper: load CSV files (raw, no groupby / merge)
# ---------------------------------------------------------------------
@st.cache_data
def load_csvs():
    """
    I load all required CSV files as raw dataframes.
    I do not perform numeric or datetime conversion here.
    I also avoid groupby and merge in this function.
    """
    data_root = Path("data")
    latest_folder = None
    if data_root.exists():
        subs = sorted([p for p in data_root.iterdir() if p.is_dir()])
        if subs:
            latest_folder = subs[-1]

    # I load the main CSV files if they exist
    preds = pd.read_csv("predictions_sample.csv") if Path("predictions_sample.csv").exists() else pd.DataFrame()
    sentiment = pd.read_csv("sentiment_scores.csv") if Path("sentiment_scores.csv").exists() else pd.DataFrame()
    combined = pd.read_csv("combined_outputs.csv") if Path("combined_outputs.csv").exists() else pd.DataFrame()

    # I prepare placeholders for data folder files
    sales = pd.DataFrame()
    products = pd.DataFrame()
    stores = pd.DataFrame()
    reviews = pd.DataFrame()

    # I read the most recent data subfolder if it exists
    if latest_folder:
        sales_path = latest_folder / "sales.csv"
        products_path = latest_folder / "products.csv"
        stores_path = latest_folder / "stores.csv"
        reviews_path = latest_folder / "reviews.csv"

        if sales_path.exists():
            sales = pd.read_csv(sales_path)
        if products_path.exists():
            products = pd.read_csv(products_path)
        if stores_path.exists():
            stores = pd.read_csv(stores_path)
        if reviews_path.exists():
            reviews = pd.read_csv(reviews_path)

    return preds, sentiment, combined, sales, products, stores, reviews


# ---------------------------------------------------------------------
# Load data (raw tables)
# ---------------------------------------------------------------------
# I load all CSVs once using the helper above
preds, sentiment, combined, sales, products, stores, reviews = load_csvs()

# ---------------------------------------------------------------------
# Light enrichment WITHOUT merge/groupby: dictionary mapping
# ---------------------------------------------------------------------
# I attach product metadata to predictions using dictionary lookups
if (
    not preds.empty
    and not products.empty
    and "product_id" in preds.columns
    and "product_id" in products.columns
):
    try:
        prod_id_map = products["product_id"].astype(str)
        if "product_name" in products.columns:
            name_map = dict(zip(prod_id_map, products["product_name"]))
            preds["product_name"] = preds["product_id"].astype(str).map(name_map)
        if "category" in products.columns:
            cat_map = dict(zip(prod_id_map, products["category"]))
            preds["category"] = preds["product_id"].astype(str).map(cat_map)
        if "base_price" in products.columns:
            price_map = dict(zip(prod_id_map, products["base_price"]))
            preds["base_price"] = preds["product_id"].astype(str).map(price_map)
    except Exception:
        pass

# I attach region information to sales using dictionary lookups
if (
    not sales.empty
    and not stores.empty
    and "store_id" in sales.columns
    and "store_id" in stores.columns
):
    try:
        if "region" in stores.columns:
            store_id_map = stores["store_id"].astype(str)
            region_map = dict(zip(store_id_map, stores["region"]))
            sales["region"] = sales["store_id"].astype(str).map(region_map)
    except Exception:
        pass

# ---------------------------------------------------------------------
# Session state for KPI focus (detail view)
# ---------------------------------------------------------------------
if "focus" not in st.session_state:
    st.session_state["focus"] = None


def set_focus(name: str):
    """I update the KPI focus name so that I can show a detail panel."""
    st.session_state["focus"] = name


# ---------------------------------------------------------------------
# Sidebar: filters and options
# ---------------------------------------------------------------------
# I build the sidebar with filters for date, product, and store
st.sidebar.header("BDSS Filters & Options")

show_date_range = st.sidebar.checkbox("Filter by forecast date", True)

min_date, max_date = None, None
if not preds.empty and "date" in preds.columns:
    try:
        tmp_dates = pd.to_datetime(preds["date"], errors="coerce")
        if tmp_dates.notna().any():
            min_date = tmp_dates.min().date()
            max_date = tmp_dates.max().date()
    except Exception:
        pass

if show_date_range and min_date:
    start_date, end_date = st.sidebar.date_input("Forecast date range", value=(min_date, max_date))
else:
    start_date, end_date = None, None

# I collect unique product and store IDs for selection
product_ids = []
store_ids = []

if not preds.empty:
    if "product_id" in preds.columns:
        unique_p = preds["product_id"].dropna().unique()
        for x in unique_p:
            try:
                v = int(str(x))
                product_ids.append(v)
            except Exception:
                continue
        product_ids = sorted(set(product_ids))

    if "store_id" in preds.columns:
        unique_s = preds["store_id"].dropna().unique()
        for x in unique_s:
            try:
                v = int(str(x))
                store_ids.append(v)
            except Exception:
                continue
        store_ids = sorted(set(store_ids))

product_options = ["All"] + product_ids if product_ids else ["All"]
store_options = ["All"] + store_ids if store_ids else ["All"]

product_selector = st.sidebar.selectbox("Filter by Product ID", options=product_options, index=0)
store_selector = st.sidebar.selectbox("Filter by Store ID", options=store_options, index=0)

download_data = st.sidebar.checkbox("Show download buttons", True)

# ---------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------
# I render the main title and subtitle of the dashboard
st.title("BUSINESS DECISION SUPPORT SYSTEM")
st.markdown(
    '<div class="bdss-subtitle">Forecasts • Sales • Sentiment • Reviews → <strong>Actionable Retail Insights</strong></div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<span class="small-note">Charts use analysis from Forecast raw CSV data for maximum stability.</span>',
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------
# Filtered forecast dataframe (no groupby / no merge)
# ---------------------------------------------------------------------
# I create a filtered copy of the predictions dataframe according to the sidebar filters
df = preds.copy()

if not df.empty:
    # I filter by date using a temporary parsed date column
    if start_date and end_date and "date" in df.columns:
        dtmp = df.copy()
        dtmp["__date_tmp__"] = pd.to_datetime(dtmp["date"], errors="coerce")
        mask = (dtmp["__date_tmp__"] >= pd.to_datetime(start_date)) & (
            dtmp["__date_tmp__"] <= pd.to_datetime(end_date)
        )
        df = dtmp[mask].drop(columns=["__date_tmp__"])

    # I filter by product ID if the user chooses a specific product
    if product_selector != "All" and "product_id" in df.columns:
        df = df[df["product_id"].astype(str) == str(product_selector)]

    # I filter by store ID if the user chooses a specific store
    if store_selector != "All" and "store_id" in df.columns:
        df = df[df["store_id"].astype(str) == str(store_selector)]

# ---------------------------------------------------------------------
# KPI row (high-level indicators)
# ---------------------------------------------------------------------
# I compute summary KPIs from the filtered data
col1, col2, col3, col4 = st.columns([1.4, 1, 1, 1])

if not df.empty and "forecast" in df.columns:
    f_tmp = pd.to_numeric(df["forecast"], errors="coerce")
    total_forecast = float(f_tmp.fillna(0).sum())
    avg_forecast = float(f_tmp.mean(skipna=True)) if f_tmp.notna().any() else 0.0
else:
    total_forecast = 0.0
    avg_forecast = 0.0

if not sentiment.empty and "sentiment_score" in sentiment.columns:
    s_tmp = pd.to_numeric(sentiment["sentiment_score"], errors="coerce")
    avg_sent = float(s_tmp.mean(skipna=True)) if s_tmp.notna().any() else 0.5
else:
    avg_sent = 0.5

product_count = len(product_ids)

# I display four KPI cards at the top
with col1:
    st.markdown(
        f'<div class="kpi bg-blue"><h3>Total forecast (filtered)</h3><p>{total_forecast:,.0f}</p></div>',
        unsafe_allow_html=True,
    )
    if st.button("View forecast details", key="kpi_forecast"):
        set_focus("forecast")

with col2:
    st.markdown(
        f'<div class="kpi bg-green"><h3>Average forecast per row</h3><p>{avg_forecast:.2f}</p></div>',
        unsafe_allow_html=True,
    )
    if st.button("View forecast distribution", key="kpi_avg_forecast"):
        set_focus("avg_forecast")

with col3:
    st.markdown(
        f'<div class="kpi bg-orange"><h3>Average sentiment score</h3><p>{avg_sent:.2f}</p></div>',
        unsafe_allow_html=True,
    )
    if st.button("View sentiment details", key="kpi_sentiment"):
        set_focus("sentiment")

with col4:
    st.markdown(
        f'<div class="kpi bg-purple"><h3>Products in sample</h3><p>{product_count}</p></div>',
        unsafe_allow_html=True,
    )

st.markdown("---")

# ---------------------------------------------------------------------
# KPI focus panel (detail view, charts + text only)
# ---------------------------------------------------------------------
# I show more detail for the KPI selected in the focus state
if st.session_state["focus"]:
    focus_label = st.session_state["focus"].upper()
    st.markdown(f"### KPI Detail View: **{focus_label}**")

    # I draw a detailed forecast time series and show sample rows as text
    if st.session_state["focus"] == "forecast":
        st.write("Row-level forecast timeline for the selected filters.")
        if not df.empty and "date" in df.columns and "forecast" in df.columns:
            df_plot = df.copy()
            df_plot["date_parsed"] = pd.to_datetime(df_plot["date"], errors="coerce")
            df_plot["forecast_num"] = pd.to_numeric(df_plot["forecast"], errors="coerce")
            df_plot = df_plot.dropna(subset=["date_parsed", "forecast_num"]).sort_values("date_parsed")

            if not df_plot.empty:
                fig = px.line(
                    df_plot,
                    x="date_parsed",
                    y="forecast_num",
                    title="Forecast over time (row-level)",
                    markers=True,
                )
                fig.update_layout(template="plotly_white", height=340)
                st.plotly_chart(fig, use_container_width=True)

            st.markdown("**Sample last 10 forecast rows (text view):**")
            tail = df.tail(10)
            st.text(tail.to_string(index=False))
        else:
            st.info("No forecast data available for the selected filters.")

    # I draw a histogram for the forecast distribution
    elif st.session_state["focus"] == "avg_forecast":
        st.write("Forecast distribution for the current filters.")
        if not df.empty and "forecast" in df.columns:
            df_hist = df.copy()
            df_hist["forecast_num"] = pd.to_numeric(df_hist["forecast"], errors="coerce")
            df_hist = df_hist.dropna(subset=["forecast_num"])
            if not df_hist.empty:
                fig = px.histogram(
                    df_hist,
                    x="forecast_num",
                    nbins=40,
                    title="Forecast value distribution (row-level)",
                )
                fig.update_layout(template="plotly_white", height=340)
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("No numeric forecast values available to plot.")
        else:
            st.info("No forecast data to show distribution.")

    # I draw sentiment distribution and sentiment over time
    elif st.session_state["focus"] == "sentiment":
        st.write("Sentiment distribution and evolution from sentiment_scores.csv.")
        if not sentiment.empty and "sentiment_score" in sentiment.columns:
            s_plot = sentiment.copy()
            s_plot["sentiment_num"] = pd.to_numeric(s_plot["sentiment_score"], errors="coerce")

            hist_df = s_plot.dropna(subset=["sentiment_num"])
            if not hist_df.empty:
                fig = px.histogram(
                    hist_df,
                    x="sentiment_num",
                    nbins=40,
                    title="Sentiment score distribution",
                )
                fig.update_layout(template="plotly_white", height=320)
                st.plotly_chart(fig, use_container_width=True)

            if "date" in s_plot.columns:
                s_plot["date_parsed"] = pd.to_datetime(s_plot["date"], errors="coerce")
                ts_df = s_plot.dropna(subset=["date_parsed", "sentiment_num"]).sort_values("date_parsed")
                if not ts_df.empty:
                    fig2 = px.scatter(
                        ts_df,
                        x="date_parsed",
                        y="sentiment_num",
                        title="Sentiment over time (row-level)",
                        opacity=0.6,
                    )
                    fig2.update_layout(template="plotly_white", height=340)
                    st.plotly_chart(fig2, use_container_width=True)
        else:
            st.info("No sentiment_scores.csv data found.")

    st.markdown("---")
    if st.button("Clear KPI focus"):
        set_focus(None)

# ---------------------------------------------------------------------
# Main visuals: forecast and sales timelines
# ---------------------------------------------------------------------
# I visualise forecast and actual sales over time
st.subheader("Time Series Views: Forecast vs Sales")

r1c1, r1c2 = st.columns(2)

with r1c1:
    st.markdown('<div class="section-title">Forecast over time (filtered)</div>', unsafe_allow_html=True)
    if not df.empty and "date" in df.columns and "forecast" in df.columns:
        df_plot = df.copy()
        df_plot["date_parsed"] = pd.to_datetime(df_plot["date"], errors="coerce")
        df_plot["forecast_num"] = pd.to_numeric(df_plot["forecast"], errors="coerce")
        df_plot = df_plot.dropna(subset=["date_parsed", "forecast_num"]).sort_values("date_parsed")

        if not df_plot.empty:
            color_col = "product_name" if "product_name" in df_plot.columns else None
            fig = px.line(
                df_plot,
                x="date_parsed",
                y="forecast_num",
                color=color_col,
                title="Forecast timeline by product (if product name available)",
                markers=True,
            )
            fig.update_layout(template="plotly_white", height=320)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No numeric forecast data available after cleaning.")
    else:
        st.info("No forecast data available.")

with r1c2:
    st.markdown('<div class="section-title">Actual sales over time</div>', unsafe_allow_html=True)
    if not sales.empty and "date" in sales.columns and "sales" in sales.columns:
        s_plot = sales.copy()
        s_plot["date_parsed"] = pd.to_datetime(s_plot["date"], errors="coerce")
        s_plot["sales_num"] = pd.to_numeric(s_plot["sales"], errors="coerce")
        s_plot = s_plot.dropna(subset=["date_parsed", "sales_num"]).sort_values("date_parsed")

        if not s_plot.empty:
            fig2 = px.line(
                s_plot,
                x="date_parsed",
                y="sales_num",
                title="Actual sales timeline (row-level)",
                markers=True,
            )
            fig2.update_layout(template="plotly_white", height=320)
            st.plotly_chart(fig2, use_container_width=True)
        else:
            st.info("No numeric sales data available after cleaning.")
    else:
        st.info("No sales.csv data found.")

st.markdown("---")

# ---------------------------------------------------------------------
# Price vs demand visuals
# ---------------------------------------------------------------------
# I analyse the relationship between price and demand (forecast + sales)
st.subheader("Price and Demand Analysis")

r2c1, r2c2 = st.columns(2)

with r2c1:
    st.markdown('<div class="section-title">Base price vs Forecast</div>', unsafe_allow_html=True)
    if not preds.empty and "base_price" in preds.columns and "forecast" in preds.columns:
        df_price = preds.copy()
        df_price["base_price_num"] = pd.to_numeric(df_price["base_price"], errors="coerce")
        df_price["forecast_num"] = pd.to_numeric(df_price["forecast"], errors="coerce")
        df_price = df_price.dropna(subset=["base_price_num", "forecast_num"])

        if not df_price.empty:
            hover_cols = ["product_name"] if "product_name" in df_price.columns else ["product_id"]
            fig_p = px.scatter(
                df_price,
                x="base_price_num",
                y="forecast_num",
                hover_data=hover_cols,
                title="Base price vs forecast (row-level)",
                opacity=0.7,
            )
            fig_p.update_layout(template="plotly_white", height=320)
            st.plotly_chart(fig_p, use_container_width=True)
        else:
            st.info("No rows with both base_price and forecast.")
    else:
        st.info("Base price not available in predictions_sample.csv or mapping not present.")

with r2c2:
    st.markdown('<div class="section-title">Selling price vs Actual sales</div>', unsafe_allow_html=True)
    if not sales.empty and "price" in sales.columns and "sales" in sales.columns:
        s_price = sales.copy()
        s_price["price_num"] = pd.to_numeric(s_price["price"], errors="coerce")
        s_price["sales_num"] = pd.to_numeric(s_price["sales"], errors="coerce")
        s_price = s_price.dropna(subset=["price_num", "sales_num"])

        if not s_price.empty:
            fig_s = px.scatter(
                s_price,
                x="price_num",
                y="sales_num",
                title="Price vs units sold (row-level)",
                opacity=0.7,
            )
            fig_s.update_layout(template="plotly_white", height=320)
            st.plotly_chart(fig_s, use_container_width=True)
        else:
            st.info("No rows with both price and sales.")
    else:
        st.info("Price column not found in sales.csv.")

st.markdown("---")

# ---------------------------------------------------------------------
# Sentiment and review quality visuals
# ---------------------------------------------------------------------
# I visualise customer sentiment and review quality
st.subheader("Customer Sentiment and Review Quality")

r3c1, r3c2 = st.columns(2)

with r3c1:
    st.markdown('<div class="section-title">Sentiment polarity distribution</div>', unsafe_allow_html=True)
    if not sentiment.empty and "sentiment_score" in sentiment.columns:
        s_copy = sentiment.copy()
        s_copy["sentiment_num"] = pd.to_numeric(s_copy["sentiment_score"], errors="coerce")
        neg_thr, pos_thr = 0.45, 0.65

        def polarity_func(v):
            if pd.isna(v):
                return "neutral"
            if v > pos_thr:
                return "positive"
            if v < neg_thr:
                return "negative"
            return "neutral"

        s_copy["polarity"] = s_copy["sentiment_num"].apply(polarity_func)
        pol_counts = s_copy["polarity"].value_counts()
        pol_df = pol_counts.reset_index()
        pol_df.columns = ["polarity", "count"]

        if not pol_df.empty:
            fig_pol = px.bar(
                pol_df,
                x="polarity",
                y="count",
                title="Counts of positive, neutral, and negative sentiment",
            )
            fig_pol.update_layout(template="plotly_white", height=320)
            st.plotly_chart(fig_pol, use_container_width=True)
        else:
            st.info("No sentiment data available after cleaning.")
    else:
        st.info("Sentiment data not available.")

with r3c2:
    st.markdown('<div class="section-title">Rating vs Sentiment (reviews)</div>', unsafe_allow_html=True)
    if not reviews.empty and "rating" in reviews.columns and "sentiment_score" in reviews.columns:
        r_plot = reviews.copy()
        r_plot["rating_num"] = pd.to_numeric(r_plot["rating"], errors="coerce")
        r_plot["sentiment_num"] = pd.to_numeric(r_plot["sentiment_score"], errors="coerce")
        r_plot = r_plot.dropna(subset=["rating_num", "sentiment_num"])

        if not r_plot.empty:
            fig_rev = px.scatter(
                r_plot,
                x="rating_num",
                y="sentiment_num",
                title="Review rating vs sentiment score (row-level)",
                opacity=0.7,
            )
            fig_rev.update_layout(template="plotly_white", height=320)
            st.plotly_chart(fig_rev, use_container_width=True)
        else:
            st.info("No rows with both rating and sentiment_score.")
    else:
        st.info("reviews.csv is missing rating or sentiment_score columns.")

st.markdown("---")

# ---------------------------------------------------------------------
# Download section – centered and colourful
# ---------------------------------------------------------------------
# I create a centered, colourful card for downloading all CSV files
if download_data:
    st.markdown("## Data Downloads")

    left, center, right = st.columns([1, 2, 1])

    with center:
        st.markdown('<div class="download-card">', unsafe_allow_html=True)
        st.markdown('<div class="download-title">Download Source CSV Files</div>', unsafe_allow_html=True)

        def to_csv_bytes(df_in: pd.DataFrame) -> bytes:
            return df_in.to_csv(index=False).encode("utf-8")

        bcol1, bcol2 = st.columns(2)

        with bcol1:
            if not preds.empty:
                st.download_button(
                    "Predictions (predictions_sample.csv)",
                    to_csv_bytes(preds),
                    file_name="predictions_sample.csv",
                    mime="text/csv",
                )
            if not combined.empty:
                st.download_button(
                    "Combined outputs (combined_outputs.csv)",
                    to_csv_bytes(combined),
                    file_name="combined_outputs.csv",
                    mime="text/csv",
                )
            if not products.empty:
                st.download_button(
                    "Products (products.csv)",
                    to_csv_bytes(products),
                    file_name="products.csv",
                    mime="text/csv",
                )

        with bcol2:
            if not sentiment.empty:
                st.download_button(
                    "Sentiment scores (sentiment_scores.csv)",
                    to_csv_bytes(sentiment),
                    file_name="sentiment_scores.csv",
                    mime="text/csv",
                )
            if not sales.empty:
                st.download_button(
                    "Sales sample (sales_sample.csv)",
                    to_csv_bytes(sales.head(1000)),
                    file_name="sales_sample.csv",
                    mime="text/csv",
                )
            if not reviews.empty:
                st.download_button(
                    "Reviews (reviews.csv)",
                    to_csv_bytes(reviews),
                    file_name="reviews.csv",
                    mime="text/csv",
                )

        st.markdown("</div>", unsafe_allow_html=True)

st.markdown("---")
st.write("BDSS Demo – I focus on improvement on Supporting Consultancy Decesions System.")
