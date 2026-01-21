import streamlit as st
import yfinance as yf
import pandas as pd
import plotly.graph_objects as go


st.set_page_config(page_title="Stock Analysis", layout="wide")

st.sidebar.title("Stock Input")
symbol = st.sidebar.text_input("Stock Symbol", value="AAPL").strip().upper()

st.sidebar.subheader("Valuation Inputs")
expected_growth = st.sidebar.slider("Expected Revenue Growth", 0, 20, 8) / 100
expected_margin = st.sidebar.slider("Expected Net Margin", 0, 30, 15) / 100
expected_pe = st.sidebar.slider("Expected PE Ratio", 10, 50, 20)

st.sidebar.subheader("Statement Period")
statement_period = st.sidebar.selectbox("Use statements", ["Annual", "Quarterly"])


@st.cache_data(show_spinner=False)
def load_price_history(ticker_symbol: str) -> pd.DataFrame:
    ticker = yf.Ticker(ticker_symbol)
    return ticker.history(period="1y")


def _get_statement_row(statement: pd.DataFrame, candidates: list[str]) -> pd.Series | None:
    for name in candidates:
        if name in statement.index:
            return statement.loc[name]
    return None


def build_financial_metrics(income_statement: pd.DataFrame, last_n: int = 3) -> pd.DataFrame:
    if income_statement is None or income_statement.empty:
        return pd.DataFrame()

    revenue = _get_statement_row(
        income_statement,
        ["Total Revenue", "TotalRevenue", "Revenue", "Total revenue"],
    )
    gross_profit = _get_statement_row(
        income_statement,
        ["Gross Profit", "GrossProfit"],
    )
    operating_income = _get_statement_row(
        income_statement,
        ["Operating Income", "Operating Income or Loss", "OperatingIncome"],
    )

    if revenue is None or gross_profit is None or operating_income is None:
        return pd.DataFrame()

    period_index = income_statement.columns
    parsed_periods = pd.to_datetime(period_index, errors="coerce")
    if parsed_periods.notna().all():
        period_index = parsed_periods

    period_sorted = sorted(period_index)
    last_periods = period_sorted[-last_n:]

    revenue = revenue[last_periods]
    gross_profit = gross_profit[last_periods]
    operating_income = operating_income[last_periods]

    metrics = pd.DataFrame(
        {
            "Revenue": revenue,
            "Revenue Growth": revenue.pct_change(),
            "Gross Margin": gross_profit / revenue,
            "Operating Margin": operating_income / revenue,
        }
    )

    metrics.index = [
        pd.to_datetime(idx).year if isinstance(idx, pd.Timestamp) else str(idx)
        for idx in metrics.index
    ]

    return metrics


def build_bote_forecast(metrics: pd.DataFrame) -> pd.DataFrame:
    if metrics is None or metrics.empty:
        return pd.DataFrame()

    revenue_series = metrics["Revenue"].dropna()
    if revenue_series.empty:
        return pd.DataFrame()

    last_revenue = revenue_series.iloc[-1]
    avg_growth = metrics["Revenue Growth"].dropna().mean()
    avg_gross_margin = metrics["Gross Margin"].dropna().mean()
    avg_operating_margin = metrics["Operating Margin"].dropna().mean()

    if pd.isna(avg_growth) or pd.isna(avg_gross_margin) or pd.isna(avg_operating_margin):
        return pd.DataFrame()

    forecast_revenue = last_revenue * (1 + avg_growth)
    forecast_gross_profit = forecast_revenue * avg_gross_margin
    forecast_operating_income = forecast_revenue * avg_operating_margin

    return pd.DataFrame(
        {
            "Revenue (Forecast)": [forecast_revenue],
            "Gross Profit (Forecast)": [forecast_gross_profit],
            "Operating Income (Forecast)": [forecast_operating_income],
        },
        index=["Next Year (BOTE)"],
    )


def label_quarters(df: pd.DataFrame, latest_year: int | None = None) -> pd.DataFrame:
    if df is None or df.empty:
        return df
    cols = pd.to_datetime(df.columns, errors="coerce")
    if cols.notna().all():
        labeled = []
        for dt in cols:
            period = pd.Period(dt, freq="Q")
            labeled.append(f"{period.year} Q{period.quarter}")
        df = df.copy()
        df.columns = labeled
        if latest_year is not None:
            df = df.loc[:, [c for c in df.columns if str(latest_year) in c]]
    return df


history_df = load_price_history(symbol)
ticker = yf.Ticker(symbol)

info = ticker.info or {}
stock_name = info.get("shortName") or info.get("longName") or symbol
current_price = info.get("regularMarketPrice")
if current_price is None:
    current_price = info.get("currentPrice")
shares_outstanding = info.get("sharesOutstanding")

st.title("Stock Analysis App")

col1, col2 = st.columns(2)
with col1:
    st.subheader("Company")
    st.write(stock_name)
with col2:
    st.subheader("Current Price")
    if current_price is None:
        st.write("N/A")
    else:
        st.write(f"${current_price:,.2f}")

st.subheader("Last 1 Year Price Trend")
if history_df.empty:
    st.warning("No historical price data found for this symbol.")
else:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=history_df.index,
            y=history_df["Close"],
            mode="lines",
            name="Close",
        )
    )
    fig.update_layout(
        xaxis_title="Date",
        yaxis_title="Price (USD)",
        margin=dict(l=20, r=20, t=40, b=20),
    )
    st.plotly_chart(fig, use_container_width=True)

st.subheader("Financial Statements")

annual_bs = ticker.balance_sheet
annual_is = ticker.financials

latest_year = None
if annual_is is not None and not annual_is.empty:
    latest_year = pd.to_datetime(annual_is.columns[0], errors="coerce").year

quarter_bs = label_quarters(ticker.quarterly_balance_sheet, latest_year=latest_year)
quarter_is = label_quarters(ticker.quarterly_financials, latest_year=latest_year)

if statement_period == "Quarterly":
    active_bs = quarter_bs
    active_is = quarter_is
    metrics_last_n = 4
else:
    active_bs = annual_bs
    active_is = annual_is
    metrics_last_n = 3

st.subheader("Simple Valuation Model")
latest_revenue = None
if active_is is not None and not active_is.empty:
    revenue_row = _get_statement_row(
        active_is,
        ["Total Revenue", "TotalRevenue", "Revenue", "Total revenue"],
    )
    if revenue_row is not None:
        latest_revenue = revenue_row.iloc[0]

if latest_revenue is None or shares_outstanding is None:
    st.write("Not enough data to estimate EPS and target price.")
else:
    forecast_revenue = latest_revenue * (1 + expected_growth)
    forecast_eps = (forecast_revenue * expected_margin) / shares_outstanding
    target_price = forecast_eps * expected_pe

    v1, v2 = st.columns(2)
    v1.metric("Forecast EPS", f"{forecast_eps:,.2f}")
    v2.metric("Target Price", f"${target_price:,.2f}")

if statement_period == "Annual":
    st.markdown("**Annual (10-K) Balance Sheet**")
    if annual_bs is None or annual_bs.empty:
        st.write("No balance sheet data found.")
    else:
        st.dataframe(annual_bs, use_container_width=True)

    st.markdown("**Annual (10-K) Income Statement**")
    if annual_is is None or annual_is.empty:
        st.write("No income statement data found.")
    else:
        st.dataframe(annual_is, use_container_width=True)
else:
    st.markdown("**Quarterly Balance Sheet (latest year)**")
    if quarter_bs is None or quarter_bs.empty:
        st.write("No quarterly balance sheet data found.")
    else:
        st.dataframe(quarter_bs, use_container_width=True)

    st.markdown("**Quarterly Income Statement (latest year)**")
    if quarter_is is None or quarter_is.empty:
        st.write("No quarterly income statement data found.")
    else:
        st.dataframe(quarter_is, use_container_width=True)

st.subheader("Financial Analysis")
metrics_df = build_financial_metrics(active_is, last_n=metrics_last_n)
if metrics_df.empty:
    st.write("Not enough data to calculate financial metrics.")
else:
    latest_label = str(metrics_df.index[-1])
    latest = metrics_df.iloc[-1]
    previous = metrics_df.iloc[-2] if len(metrics_df) > 1 else None

    delta_growth = None
    delta_gross = None
    delta_operating = None
    if previous is not None:
        if pd.notna(previous["Revenue Growth"]) and pd.notna(latest["Revenue Growth"]):
            delta_growth = latest["Revenue Growth"] - previous["Revenue Growth"]
        if pd.notna(previous["Gross Margin"]) and pd.notna(latest["Gross Margin"]):
            delta_gross = latest["Gross Margin"] - previous["Gross Margin"]
        if pd.notna(previous["Operating Margin"]) and pd.notna(latest["Operating Margin"]):
            delta_operating = latest["Operating Margin"] - previous["Operating Margin"]

    st.subheader(f"Latest Period Summary ({latest_label})")
    m1, m2, m3 = st.columns(3)
    m1.metric(
        "Revenue Growth",
        f"{latest['Revenue Growth']:.1%}",
        None if delta_growth is None else f"{delta_growth:.1%}",
    )
    m2.metric(
        "Gross Margin",
        f"{latest['Gross Margin']:.1%}",
        None if delta_gross is None else f"{delta_gross:.1%}",
    )
    m3.metric(
        "Operating Margin",
        f"{latest['Operating Margin']:.1%}",
        None if delta_operating is None else f"{delta_operating:.1%}",
    )

    st.divider()
    st.subheader("Detailed Metrics")

    display_df = metrics_df.copy()
    display_df["Revenue Growth (%)"] = display_df["Revenue Growth"] * 100
    display_df["Gross Margin (%)"] = display_df["Gross Margin"] * 100
    display_df["Operating Margin (%)"] = display_df["Operating Margin"] * 100
    display_df = display_df.drop(columns=["Revenue Growth", "Gross Margin", "Operating Margin"])
    display_df = display_df.rename_axis("Period").reset_index()

    st.dataframe(
        display_df,
        column_config={
            "Period": st.column_config.TextColumn("Period"),
            "Revenue": st.column_config.NumberColumn(
                "Revenue",
                help="Total revenue for the year",
                format="%,.0f",
            ),
            "Revenue Growth (%)": st.column_config.NumberColumn(
                "Revenue Growth",
                help="Year-over-year revenue growth",
                format="%.1f%%",
            ),
            "Gross Margin (%)": st.column_config.ProgressColumn(
                "Gross Margin",
                help="Gross profit as a percentage of revenue",
                format="%.1f%%",
                min_value=0,
                max_value=100,
            ),
            "Operating Margin (%)": st.column_config.NumberColumn(
                "Operating Margin",
                help="Operating income as a percentage of revenue",
                format="%.1f%%",
            ),
        },
        hide_index=True,
        use_container_width=True,
    )

    st.subheader("Trend Analysis")
    st.line_chart(
        display_df.set_index("Period")[["Revenue Growth (%)", "Gross Margin (%)", "Operating Margin (%)"]]
    )

st.subheader("BOTE Forecast")
forecast_df = build_bote_forecast(metrics_df)
if forecast_df.empty:
    st.write("Not enough data to build a simple BOTE forecast.")
else:
    st.write(
        "Assumption: forecast uses average revenue growth, gross margin, and operating margin "
        f"from the last {metrics_last_n} periods."
    )
    st.dataframe(
        forecast_df.style.format(
            {
                "Revenue (Forecast)": "{:,.0f}",
                "Gross Profit (Forecast)": "{:,.0f}",
                "Operating Income (Forecast)": "{:,.0f}",
            }
        ),
        use_container_width=True,
    )
