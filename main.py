import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from pathlib import Path
import time


st.set_page_config(page_title="Stock Analysis", layout="wide")

st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["Stock Analysis", "My Portfolio"], index=0)

st.sidebar.subheader("Auto Refresh")
auto_refresh = st.sidebar.checkbox("Enable auto refresh", value=False)
refresh_seconds = st.sidebar.number_input(
    "Refresh interval (seconds)",
    min_value=30,
    max_value=3600,
    value=300,
    step=30,
)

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


@st.cache_data(show_spinner=False)
def load_price_history_bulk(tickers: list[str], period: str = "1y") -> pd.DataFrame:
    data = yf.download(tickers, period=period, auto_adjust=True, progress=False)
    if data.empty:
        return pd.DataFrame()
    if isinstance(data.columns, pd.MultiIndex):
        prices = data["Close"].copy()
    else:
        prices = data.rename("Close").to_frame()
    prices = prices.dropna(how="all")
    return prices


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
    metrics = metrics.replace([np.inf, -np.inf], np.nan)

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


def format_period_labels(periods: list, mode: str) -> list[str]:
    labels = []
    for period in periods:
        if isinstance(period, pd.Timestamp):
            if mode == "Quarterly":
                q = pd.Period(period, freq="Q")
                labels.append(f"{q.year} Q{q.quarter}")
            else:
                labels.append(str(period.year))
        else:
            labels.append(str(period))
    return labels


def render_money_table(df: pd.DataFrame, empty_message: str) -> None:
    if df is None or df.empty:
        st.write(empty_message)
        return

    numeric_cols = df.select_dtypes(include="number").columns
    if len(numeric_cols) == 0:
        st.dataframe(df, use_container_width=True)
        return

    money_format = {col: "${:,.0f}" for col in numeric_cols}
    st.dataframe(df.style.format(money_format), use_container_width=True)


def build_cashflow_report(
    cashflow: pd.DataFrame,
    income: pd.DataFrame,
    balance: pd.DataFrame,
    market_cap: int | float | None,
    last_n: int,
    mode: str,
) -> tuple[pd.DataFrame, list[str]]:
    insights: list[str] = []
    if cashflow is None or cashflow.empty or income is None or income.empty:
        return pd.DataFrame(), insights

    ocf = _get_statement_row(cashflow, ["Operating Cash Flow", "Total Cash From Operating Activities"])
    capex = _get_statement_row(
        cashflow,
        ["Capital Expenditure", "Capital Expenditures", "CapitalExpenditure", "Capital Expenditure Reported"],
    )
    fcf = _get_statement_row(cashflow, ["Free Cash Flow"])
    investing = _get_statement_row(
        cashflow,
        ["Investing Cash Flow", "Total Cashflows From Investing Activities", "Net Cash From Investing Activities"],
    )
    financing = _get_statement_row(
        cashflow,
        ["Financing Cash Flow", "Total Cashflows From Financing Activities", "Net Cash From Financing Activities"],
    )
    issuance_debt = _get_statement_row(
        cashflow,
        ["Issuance Of Debt", "Issuance of Debt", "Net Issuance Payments Of Debt", "Net Long Term Debt Issuance"],
    )
    net_income = _get_statement_row(income, ["Net Income", "NetIncome"])
    revenue = _get_statement_row(income, ["Total Revenue", "TotalRevenue", "Revenue"])
    ar = _get_statement_row(balance, ["Net Receivables", "Accounts Receivable", "AccountsReceivable"])
    inventory = _get_statement_row(balance, ["Inventory"])

    periods = None
    for series in [ocf, capex, fcf, net_income, revenue, ar, inventory, investing, financing, issuance_debt]:
        if series is not None:
            periods = list(series.index)
            break
    if periods is None:
        return pd.DataFrame(), insights

    periods.sort()
    last_periods = periods[-last_n:]

    rows = {}
    for name, series in [
        ("OCF", ocf),
        ("CapEx", capex),
        ("FCF", fcf),
        ("Net Income", net_income),
        ("Revenue", revenue),
        ("Accounts Receivable", ar),
        ("Inventory", inventory),
        ("Investing CF", investing),
        ("Financing CF", financing),
        ("Debt Issuance", issuance_debt),
    ]:
        if series is not None:
            rows[name] = series[last_periods]

    df = pd.DataFrame(rows)
    if "FCF" not in df and "OCF" in df and "CapEx" in df:
        df["FCF"] = df["OCF"] - df["CapEx"]

    if "OCF" in df and "Net Income" in df:
        df["Cash Conversion"] = df["OCF"] / df["Net Income"]

    if "FCF" in df and market_cap:
        df["FCF Yield"] = df["FCF"] / market_cap

    if "Revenue" in df:
        df["Revenue Growth"] = df["Revenue"].pct_change()
    if "Accounts Receivable" in df:
        df["AR Growth"] = df["Accounts Receivable"].pct_change()
    if "Inventory" in df:
        df["Inventory Growth"] = df["Inventory"].pct_change()

    if "OCF" in df:
        df["OCF Change"] = df["OCF"].diff()
        df["OCF Growth"] = df["OCF"].pct_change()
    df = df.replace([np.inf, -np.inf], np.nan)

    # Alerts
    if "Cash Conversion" in df:
        if (df["Cash Conversion"] < 1.0).all():
            insights.append("Cash conversion ratio is consistently below 1.0.")
        else:
            insights.append("Cash conversion ratio is not consistently below 1.0.")

    if "Revenue Growth" in df:
        ar_flag = False
        inv_flag = False
        if "AR Growth" in df:
            ar_flag = (df["AR Growth"] > df["Revenue Growth"]).iloc[1:].any()
        if "Inventory Growth" in df:
            inv_flag = (df["Inventory Growth"] > df["Revenue Growth"]).iloc[1:].any()
        if ar_flag:
            insights.append("Accounts receivable grew faster than revenue at least once.")
        if inv_flag:
            insights.append("Inventory grew faster than revenue at least once.")
        if not ar_flag and not inv_flag:
            insights.append("Working capital growth did not outpace revenue.")

    if "Debt Issuance" in df and "OCF Change" in df:
        stress = (df["Debt Issuance"] > 0) & (df["OCF Change"] <= 0)
        if stress.any():
            stress_periods = format_period_labels(list(df.index[stress]), mode)
            insights.append(
                f"Potential financing stress: debt issuance while OCF flat/declining in {', '.join(stress_periods)}."
            )
        else:
            insights.append("No financing stress detected per rule.")

    if "OCF" in df and "Investing CF" in df and len(df) >= 3:
        start = df.index[0]
        end = df.index[-1]
        if df.loc[start, "OCF"] != 0:
            ocf_growth = (df.loc[end, "OCF"] / df.loc[start, "OCF"]) - 1
            investing_sum = df.loc[df.index[1]:, "Investing CF"].sum()
            insights.append(
                f"OCF growth from {format_period_labels([start], mode)[0]} to "
                f"{format_period_labels([end], mode)[0]}: {ocf_growth:.2%}; "
                f"cumulative investing cash flow over the window: {investing_sum:,.0f}."
            )

    df.index = format_period_labels(list(df.index), mode)
    return df, insights


def build_quality_summary(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for name, df in tables.items():
        if df is None or df.empty:
            rows.append({"Section": name, "Status": "Missing", "Missing Cells": None, "Inf Cells": None})
            continue
        numeric = df.select_dtypes(include="number")
        if numeric.empty:
            rows.append({"Section": name, "Status": "OK", "Missing Cells": 0, "Inf Cells": 0})
            continue
        missing = int(numeric.isna().sum().sum())
        infs = int(np.isinf(numeric.to_numpy()).sum())
        status = "OK" if missing == 0 and infs == 0 else "Check"
        rows.append(
            {"Section": name, "Status": status, "Missing Cells": missing, "Inf Cells": infs}
        )
    return pd.DataFrame(rows)


if page == "Stock Analysis":
    history_df = load_price_history(symbol)
    ticker = yf.Ticker(symbol)

    info = ticker.info or {}
    stock_name = info.get("shortName") or info.get("longName") or symbol
    current_price = info.get("regularMarketPrice")
    if current_price is None:
        current_price = info.get("currentPrice")
    shares_outstanding = info.get("sharesOutstanding")

    st.title("Stock Analysis App")

    annual_bs = ticker.balance_sheet
    annual_is = ticker.financials
    annual_cf = ticker.cashflow

    latest_year = None
    if annual_is is not None and not annual_is.empty:
        latest_year = pd.to_datetime(annual_is.columns[0], errors="coerce").year

    quarter_bs_raw = ticker.quarterly_balance_sheet
    quarter_is_raw = ticker.quarterly_financials
    quarter_cf_raw = ticker.quarterly_cashflow

    quarter_bs = label_quarters(quarter_bs_raw, latest_year=latest_year)
    quarter_is = label_quarters(quarter_is_raw, latest_year=latest_year)

    if statement_period == "Quarterly":
        active_bs = quarter_bs_raw
        active_is = quarter_is_raw
        active_cf = quarter_cf_raw
        metrics_last_n = 4
    else:
        active_bs = annual_bs
        active_is = annual_is
        active_cf = annual_cf
        metrics_last_n = 3

    metrics_df = build_financial_metrics(active_is, last_n=metrics_last_n)
    forecast_df = build_bote_forecast(metrics_df)
    report_df, report_insights = build_cashflow_report(
        active_cf,
        active_is,
        active_bs,
        market_cap=info.get("marketCap"),
        last_n=4,
        mode=statement_period,
    )

    tabs = st.tabs(
        ["Overview", "Statements", "Analysis", "Report", "Data Quality"]
    )

    with tabs[0]:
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

    st.subheader("Revenue Distribution")
    revenue_row = None
    if active_is is not None and not active_is.empty:
        revenue_row = _get_statement_row(
            active_is,
            ["Total Revenue", "TotalRevenue", "Revenue", "Total revenue"],
        )
    if revenue_row is None or revenue_row.empty:
        st.write("No revenue data available for distribution.")
    else:
        period_index = revenue_row.index
        parsed_periods = pd.to_datetime(period_index, errors="coerce")
        if parsed_periods.notna().all():
            period_index = parsed_periods
        period_sorted = sorted(period_index)
        last_periods = period_sorted[-4:]
        revenue_subset = revenue_row[last_periods].astype(float)
        labels = format_period_labels(list(revenue_subset.index), statement_period)
        total_revenue = revenue_subset.sum()
        revenue_dist = pd.DataFrame(
            {
                "Period": labels,
                "Revenue": revenue_subset.values,
                "Share of Total": revenue_subset.values / total_revenue if total_revenue else 0,
            }
        )
        st.dataframe(
            revenue_dist.style.format(
                {"Revenue": "${:,.0f}", "Share of Total": "{:.2%}"}
            ),
            use_container_width=True,
            hide_index=True,
        )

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

    with tabs[1]:
        st.subheader("Financial Statements")
        st.write(f"Using **{statement_period}** statements.")

        if statement_period == "Annual":
            st.markdown("**Annual (10-K) Balance Sheet**")
            render_money_table(annual_bs, "No balance sheet data found.")

            st.markdown("**Annual (10-K) Income Statement**")
            render_money_table(annual_is, "No income statement data found.")
        else:
            st.markdown("**Quarterly Balance Sheet (latest year)**")
            render_money_table(quarter_bs, "No quarterly balance sheet data found.")

            st.markdown("**Quarterly Income Statement (latest year)**")
            render_money_table(quarter_is, "No quarterly income statement data found.")

    with tabs[2]:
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
            v1.metric("Forecast EPS", f"${forecast_eps:,.2f}")
            v2.metric("Target Price", f"${target_price:,.2f}")

        st.subheader("Financial Analysis")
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
                        format="$%,.0f",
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
                        "Revenue (Forecast)": "${:,.0f}",
                        "Gross Profit (Forecast)": "${:,.0f}",
                        "Operating Income (Forecast)": "${:,.0f}",
                    }
                ),
                use_container_width=True,
            )

    with tabs[3]:
        st.subheader("Fundamental Report")
        if report_df.empty:
            st.write("Not enough cash flow data to generate the report.")
        else:
            st.markdown(
                f"**Scope:** {statement_period} statements, last {len(report_df)} periods."
            )
            st.dataframe(
                report_df.style.format(
                    {
                        "OCF": "${:,.0f}",
                        "CapEx": "${:,.0f}",
                        "FCF": "${:,.0f}",
                        "Net Income": "${:,.0f}",
                        "Revenue": "${:,.0f}",
                        "Cash Conversion": "{:.2f}",
                        "FCF Yield": "{:.2%}",
                        "Revenue Growth": "{:.2%}",
                        "AR Growth": "{:.2%}",
                        "Inventory Growth": "{:.2%}",
                        "OCF Growth": "{:.2%}",
                    }
                ),
                use_container_width=True,
            )

            report_lines = [
                f"## Fundamental Report ({statement_period})",
                f"Symbol: {symbol}",
                f"Periods: {', '.join(report_df.index.tolist())}",
                "",
                "Key insights:",
            ] + [f"- {line}" for line in report_insights]

            report_text = "\n".join(report_lines)
            st.markdown(report_text)
            st.download_button(
                "Download report (Markdown)",
                data=report_text,
                file_name=f"{symbol.lower()}_report.md",
                mime="text/markdown",
            )

    with tabs[4]:
        st.subheader("Data Quality Checks")
        quality_df = build_quality_summary(
            {
                "Active Income Statement": active_is,
                "Active Balance Sheet": active_bs,
                "Active Cash Flow": active_cf,
                "Financial Metrics": metrics_df,
                "Fundamental Report": report_df,
            }
        )
        st.dataframe(quality_df, hide_index=True, use_container_width=True)

        if info.get("marketCap") is None:
            st.warning("Market cap is missing; FCF Yield cannot be computed.")

        if (quality_df["Status"] == "Check").any():
            st.warning("Some sections contain missing or infinite values. Review the tables above.")
        else:
            st.success("No obvious numeric issues detected in the derived tables.")
else:
    st.title("My Portfolio")
    st.write("Build and edit your portfolio to estimate beta and Sharpe ratio.")

    portfolio_path = Path("portfolio.csv")
    if "portfolio_df" not in st.session_state:
        if portfolio_path.exists():
            st.session_state.portfolio_df = pd.read_csv(portfolio_path)
        else:
            st.session_state.portfolio_df = pd.DataFrame(
                {"Ticker": ["VST", "AAPL"], "Shares": [10, 5], "Price": [None, None]}
            )

    portfolio_df = st.data_editor(
        st.session_state.portfolio_df,
        num_rows="dynamic",
        use_container_width=True,
        key="portfolio_editor",
    )
    st.session_state.portfolio_df = portfolio_df

    save_col, load_col = st.columns(2)
    with save_col:
        if st.button("Save portfolio to CSV"):
            portfolio_df.to_csv(portfolio_path, index=False)
            st.success(f"Saved to {portfolio_path}.")
    with load_col:
        if st.button("Reload from CSV"):
            if portfolio_path.exists():
                st.session_state.portfolio_df = pd.read_csv(portfolio_path)
                st.success("Reloaded portfolio from CSV.")
            else:
                st.warning("No portfolio.csv found to reload.")

    benchmark = st.text_input("Benchmark (for beta)", value="SPY").strip().upper()
    lookback = st.selectbox("Lookback window", ["6mo", "1y", "2y"], index=1)
    risk_free_rate = st.slider("Risk-free rate (annual %)", 0.0, 10.0, 2.0) / 100

    portfolio_df = portfolio_df.dropna(subset=["Ticker"])
    portfolio_df["Ticker"] = portfolio_df["Ticker"].astype(str).str.upper().str.strip()
    portfolio_df = portfolio_df[portfolio_df["Ticker"] != ""]

    if portfolio_df.empty:
        st.info("Add at least one ticker to compute portfolio metrics.")
    else:
        tickers = portfolio_df["Ticker"].tolist()
        price_df = load_price_history_bulk(tickers + [benchmark], period=lookback)
        if price_df.empty:
            st.warning("No price data found for the selected tickers.")
        else:
            if benchmark in price_df.columns:
                benchmark_prices = price_df[benchmark]
                asset_prices = price_df.drop(columns=[benchmark], errors="ignore")
            else:
                benchmark_prices = None
                asset_prices = price_df

            latest_prices = asset_prices.iloc[-1]
            portfolio_df["Latest Price"] = portfolio_df["Ticker"].map(latest_prices)
            portfolio_df["Price"] = portfolio_df["Price"].fillna(portfolio_df["Latest Price"])
            portfolio_df["Shares"] = pd.to_numeric(portfolio_df["Shares"], errors="coerce").fillna(0)
            portfolio_df["Market Value"] = portfolio_df["Shares"] * portfolio_df["Price"]
            total_value = portfolio_df["Market Value"].sum()

            st.markdown("**Portfolio Holdings**")
            st.dataframe(
                portfolio_df.style.format(
                    {
                        "Shares": "{:,.2f}",
                        "Price": "${:,.2f}",
                        "Latest Price": "${:,.2f}",
                        "Market Value": "${:,.2f}",
                    }
                ),
                use_container_width=True,
            )
            st.metric("Total Portfolio Value", f"${total_value:,.2f}")

            returns = asset_prices.pct_change().dropna(how="all")
            if total_value > 0:
                weights = portfolio_df.set_index("Ticker")["Market Value"] / total_value
                weights = weights.reindex(returns.columns).fillna(0)
                portfolio_returns = returns.mul(weights, axis=1).sum(axis=1)

                if benchmark_prices is not None:
                    benchmark_returns = benchmark_prices.pct_change().dropna()
                    aligned = pd.concat([portfolio_returns, benchmark_returns], axis=1).dropna()
                    aligned.columns = ["Portfolio", "Benchmark"]
                    cov = aligned["Portfolio"].cov(aligned["Benchmark"])
                    var = aligned["Benchmark"].var()
                    beta = cov / var if var != 0 else np.nan
                else:
                    beta = np.nan

                excess = portfolio_returns - (risk_free_rate / 252)
                sharpe = excess.mean() / excess.std() * np.sqrt(252) if excess.std() != 0 else np.nan

                c1, c2 = st.columns(2)
                c1.metric("Portfolio Beta", f"{beta:.2f}" if pd.notna(beta) else "N/A")
                c2.metric("Sharpe Ratio", f"{sharpe:.2f}" if pd.notna(sharpe) else "N/A")

                st.subheader("Portfolio vs Benchmark")
                if benchmark_prices is not None:
                    chart_df = pd.DataFrame(
                        {
                            "Portfolio": (1 + portfolio_returns).cumprod(),
                            benchmark: (1 + benchmark_returns).cumprod(),
                        }
                    )
                    st.line_chart(chart_df, use_container_width=True)
            else:
                st.warning("Total portfolio value is 0. Check shares/prices.")

if auto_refresh:
    st.caption(f"Auto refresh enabled: every {int(refresh_seconds)} seconds.")
    time.sleep(refresh_seconds)
    st.experimental_rerun()
