
import json
import os

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from demo_data import demo_data as generate_demo_data


st.set_page_config(
    page_title="Finance Dashboard",
    page_icon="💰",
    layout="wide"
)

CATEGORY_FILE = "categories.json"
BUDGET_FILE = "budgets.json"
CUR = "₹"
MAX_AI_QUESTIONS = 15  # live AI questions per browser session (protects API quota)
MAX_SUGGESTION_MERCHANTS = 30  # merchants sent per AI categorization request
PALETTE = px.colors.qualitative.Pastel


# ----------------------------------------------------------------------------
# Custom styling
# ----------------------------------------------------------------------------

st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem;}
    div[data-testid="stMetric"] {
        background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
        border: 1px solid #334155;
        border-radius: 14px;
        padding: 16px 20px;
        box-shadow: 0 4px 14px rgba(0,0,0,.25);
    }
    div[data-testid="stMetric"] label {
        color: #94a3b8 !important;
    }
    .insight {
        background:#0f172a;
        border-left:4px solid #6366f1;
        padding:10px 16px;
        border-radius:8px;
        margin-bottom:8px;
        color:#e2e8f0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ----------------------------------------------------------------------------
# JSON helpers
# ----------------------------------------------------------------------------

def load_json(path: str, default):
    if os.path.exists(path):
        with open(path, "r") as f:
            return json.load(f)
    return default


def save_json(path: str, data) -> None:
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


if "categories" not in st.session_state:
    st.session_state.categories = load_json(
        CATEGORY_FILE,
        {"Uncategorized": []}
    )

if "budgets" not in st.session_state:
    st.session_state.budgets = load_json(
        BUDGET_FILE,
        {}
    )


# ----------------------------------------------------------------------------
# Data layer
# ----------------------------------------------------------------------------

def categorize(df: pd.DataFrame) -> pd.DataFrame:
    """Keyword contains matching for transaction categorization."""

    df = df.copy()
    df["Category"] = "Uncategorized"

    details = df["Details"].str.lower()

    for category, keywords in st.session_state.categories.items():

        keywords = [
            k.lower().strip()
            for k in keywords
            if k.strip()
        ]

        if category == "Uncategorized" or not keywords:
            continue

        mask = details.apply(
            lambda d: any(k in d for k in keywords)
        )

        df.loc[mask, "Category"] = category

    return df


@st.cache_data(show_spinner=False)
def parse_csv(file) -> pd.DataFrame:

    df = pd.read_csv(file)

    df.columns = [c.strip() for c in df.columns]

    df["Amount"] = (
        df["Amount"]
        .astype(str)
        .str.replace(",", "")
        .astype(float)
    )

    df["Date"] = pd.to_datetime(
        df["Date"],
        format="%d %b %Y",
        errors="coerce"
    )

    if df["Date"].isna().all():
        df["Date"] = pd.to_datetime(
            df["Date"],
            dayfirst=True,
            errors="coerce"
        )

    df["Details"] = df["Details"].astype(str)

    return df.dropna(subset=["Date"])


# Imported demo data is cached by Streamlit.
@st.cache_data(show_spinner=False)
def demo_data() -> pd.DataFrame:
    return generate_demo_data()


# ----------------------------------------------------------------------------
# Category helpers
# ----------------------------------------------------------------------------

def add_keyword(category: str, keyword: str) -> None:

    keyword = keyword.strip()

    kws = st.session_state.categories[category]

    if keyword and keyword not in kws:
        kws.append(keyword)

        save_json(
            CATEGORY_FILE,
            st.session_state.categories
        )


# ----------------------------------------------------------------------------
# Formatting and visualization helpers
# ----------------------------------------------------------------------------

def style(fig, height=380):

    fig.update_layout(
        template="plotly_dark",
        height=height,
        margin=dict(l=10, r=10, t=50, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", y=-0.15),
    )

    return fig


def money(x: float) -> str:
    return f"{CUR}{x:,.0f}"


# ----------------------------------------------------------------------------
# Spending insights
# ----------------------------------------------------------------------------

def render_insights(debits: pd.DataFrame) -> None:

    if debits.empty:
        return

    top = (
        debits.groupby("Category")["Amount"]
        .sum()
        .sort_values(ascending=False)
    )

    tips = [
        f"💡 Your biggest spending category is "
        f"<b>{top.index[0]}</b> "
        f"({money(top.iloc[0])}, "
        f"{top.iloc[0] / top.sum():.0%} of expenses)."
    ]

    monthly = debits.groupby("Month")["Amount"].sum()

    if len(monthly) >= 2 and monthly.iloc[-2] > 0:

        chg = (
            (monthly.iloc[-1] - monthly.iloc[-2])
            / monthly.iloc[-2]
        )

        arrow = "📈 up" if chg > 0 else "📉 down"

        tips.append(
            f"{arrow} <b>{abs(chg):.0%}</b> "
            f"in spending vs. last month."
        )

    biggest = debits.loc[
        debits["Amount"].idxmax()
    ]

    tips.append(
        f"🧾 Largest single expense: "
        f"<b>{biggest['Details']}</b> "
        f"({money(biggest['Amount'])})."
    )

    for t in tips:
        st.markdown(
            f'<div class="insight">{t}</div>',
            unsafe_allow_html=True
        )


# ----------------------------------------------------------------------------
# Main application
# ----------------------------------------------------------------------------

def main():

    st.title("💰 Personal Finance Dashboard")

    st.caption(
        "Upload a bank statement, auto-categorize spending, "
        "track budgets and spot trends."
    )

    # ------------------------------------------------------------------------
    # Sidebar: Data source
    # ------------------------------------------------------------------------

    with st.sidebar:

        st.header("📂 Data")

        uploaded = st.file_uploader(
            "Transaction CSV",
            type=["csv"]
        )

        use_demo = st.toggle(
            "Use demo data",
            value=False,
            help="Great for a quick walkthrough"
        )

    if uploaded is not None:

        source_id, raw = (
            f"file:{uploaded.name}:{uploaded.size}",
            None
        )

        try:
            raw = parse_csv(uploaded)

        except Exception as e:
            st.error(f"Error processing file: {e}")
            return

    elif use_demo:

        source_id, raw = "demo", demo_data()

    else:

        st.info(
            "👈 Upload a CSV "
            "(columns: Date, Details, Amount, Debit/Credit) "
            "or toggle **demo data**."
        )

        return

    # ------------------------------------------------------------------------
    # Categorize transactions
    # ------------------------------------------------------------------------

    if st.session_state.get("source_id") != source_id:

        st.session_state.source_id = source_id

        st.session_state.df = categorize(raw)

    df = st.session_state.df

    df["Month"] = (
        df["Date"]
        .dt.to_period("M")
        .astype(str)
    )

    # ------------------------------------------------------------------------
    # Sidebar: Filters
    # ------------------------------------------------------------------------

    with st.sidebar:

        st.header("🔎 Filters")

        dmin = df["Date"].min().date()
        dmax = df["Date"].max().date()

        rng = st.date_input(
            "Date range",
            (dmin, dmax),
            min_value=dmin,
            max_value=dmax
        )

        cats = st.multiselect(
            "Categories",
            sorted(df["Category"].unique()),
            default=sorted(df["Category"].unique())
        )

    if isinstance(rng, tuple) and len(rng) == 2:
        start, end = rng
    else:
        start, end = dmin, dmax

    view = df[
        (df["Date"].dt.date >= start)
        & (df["Date"].dt.date <= end)
    ]

    debits = view[
        (view["Debit/Credit"] == "Debit")
        & (view["Category"].isin(cats))
    ]

    credits = view[
        view["Debit/Credit"] == "Credit"
    ]

    # ------------------------------------------------------------------------
    # Dashboard tabs
    # ------------------------------------------------------------------------

    tab_over, tab_tx, tab_budget, tab_income, tab_ai = st.tabs(
        [
            "📊 Overview",
            "🧾 Transactions",
            "🎯 Budgets",
            "💵 Income",
            "🤖 AI Copilot"
        ]
    )

    # =========================================================================
    # OVERVIEW TAB
    # =========================================================================

    with tab_over:

        spent = debits["Amount"].sum()
        earned = credits["Amount"].sum()

        days = max(
            (end - start).days + 1,
            1
        )

        monthly = debits.groupby("Month")["Amount"].sum()

        delta = None

        if len(monthly) >= 2 and monthly.iloc[-2] > 0:

            delta = (
                f"{(monthly.iloc[-1] - monthly.iloc[-2]) / monthly.iloc[-2]:+.1%} MoM"
            )

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Total Spent",
            money(spent),
            delta,
            delta_color="inverse"
        )

        c2.metric(
            "Total Received",
            money(earned)
        )

        c3.metric(
            "Net Savings",
            money(earned - spent)
        )

        c4.metric(
            "Avg Daily Spend",
            money(spent / days)
        )

        st.write("")

        render_insights(debits)

        if debits.empty:

            st.warning(
                "No expenses match the current filters."
            )

        else:

            # Expenses by category
            left, right = st.columns(2)

            totals = (
                debits.groupby("Category")["Amount"]
                .sum()
                .reset_index()
                .sort_values("Amount", ascending=False)
            )

            fig = px.pie(
                totals,
                values="Amount",
                names="Category",
                hole=0.55,
                title="Expenses by Category",
                color_discrete_sequence=PALETTE
            )

            fig.update_traces(
                textposition="inside",
                textinfo="percent"
            )

            left.plotly_chart(
                style(fig),
                use_container_width=True
            )

            # Monthly income vs expenses
            flow = (
                view.groupby(["Month", "Debit/Credit"])["Amount"]
                .sum()
                .reset_index()
            )

            fig = px.bar(
                flow,
                x="Month",
                y="Amount",
                color="Debit/Credit",
                barmode="group",
                title="Monthly Income vs Expenses",
                color_discrete_map={
                    "Debit": "#f87171",
                    "Credit": "#34d399"
                }
            )

            right.plotly_chart(
                style(fig),
                use_container_width=True
            )

            # Category spending by month
            left, right = st.columns(2)

            cat_month = (
                debits.groupby(["Month", "Category"])["Amount"]
                .sum()
                .reset_index()
            )

            fig = px.bar(
                cat_month,
                x="Month",
                y="Amount",
                color="Category",
                title="Category Spend by Month",
                color_discrete_sequence=PALETTE
            )

            left.plotly_chart(
                style(fig),
                use_container_width=True
            )

            # Top 10 merchants
            top = (
                debits.groupby("Details")["Amount"]
                .sum()
                .nlargest(10)
                .reset_index()
                .sort_values("Amount")
            )

            fig = px.bar(
                top,
                x="Amount",
                y="Details",
                orientation="h",
                title="Top 10 Merchants",
                color="Amount",
                color_continuous_scale="Purples"
            )

            fig.update_coloraxes(
                showscale=False
            )

            right.plotly_chart(
                style(fig),
                use_container_width=True
            )

            # Cumulative spending
            daily = (
                debits.groupby("Date")["Amount"]
                .sum()
                .sort_index()
                .cumsum()
                .reset_index()
            )

            fig = go.Figure(
                go.Scatter(
                    x=daily["Date"],
                    y=daily["Amount"],
                    fill="tozeroy",
                    line=dict(color="#818cf8")
                )
            )

            fig.update_layout(
                title="Cumulative Spending"
            )

            st.plotly_chart(
                style(fig, 320),
                use_container_width=True
            )

    # =========================================================================
    # TRANSACTIONS TAB
    # =========================================================================

    with tab_tx:

        st.subheader("Categorize your expenses")

        col_a, col_b = st.columns([3, 1])

        new_cat = col_a.text_input(
            "New category name",
            label_visibility="collapsed",
            placeholder="New category name (e.g. Groceries)"
        )

        if (
            col_b.button(
                "➕ Add category",
                use_container_width=True
            )
            and new_cat.strip()
        ):

            if new_cat not in st.session_state.categories:

                st.session_state.categories[new_cat] = []

                save_json(
                    CATEGORY_FILE,
                    st.session_state.categories
                )

                st.rerun()

        # ---- AI category suggestions (user reviews before anything is saved) ----
        with st.expander("🤖 Suggest categories with AI", expanded=False):

            from ai_categorize import (
                acceptance,
                apply_suggestions,
                merchant_summary,
                suggest_categories,
            )
            from finance_ai import AIUnavailableError

            summary = merchant_summary(
                debits, limit=MAX_SUGGESTION_MERCHANTS
            )

            if summary.empty:
                st.info("No uncategorized expenses in the current view.")
            else:
                st.caption(
                    f"{len(summary)} uncategorized merchants, largest first. "
                    "Only cleaned merchant names are sent to the AI, never "
                    "amounts or dates, and nothing is saved until you "
                    "review and apply."
                )

                if st.button("✨ Get suggestions", key="ai_suggest"):

                    if (
                        st.session_state.get("ai_calls", 0)
                        >= MAX_AI_QUESTIONS
                    ):
                        st.warning(
                            "AI request limit reached for this session. "
                            "You can still categorize manually below."
                        )
                    else:
                        try:
                            with st.spinner("Asking Gemini..."):
                                suggested = suggest_categories(
                                    list(summary.index),
                                    list(st.session_state.categories)
                                )

                            st.session_state.ai_calls = (
                                st.session_state.get("ai_calls", 0) + 1
                            )
                            st.session_state.ai_suggested = suggested

                            st.session_state.ai_suggestions = pd.DataFrame({
                                "Apply": True,
                                "Merchant": list(suggested),
                                "Suggested category": list(suggested.values()),
                                "Total spend": [
                                    round(float(summary.at[m, "Total"]), 2)
                                    for m in suggested
                                ],
                                "Transactions": [
                                    int(summary.at[m, "Transactions"])
                                    for m in suggested
                                ],
                            })

                        except AIUnavailableError as ai_error:
                            st.warning(ai_error.user_message)
                        except Exception:
                            st.warning(
                                "Couldn't get suggestions right now. "
                                "Please try again."
                            )

                if "ai_suggestions" in st.session_state:

                    if st.session_state.ai_suggestions.empty:
                        st.info(
                            "The AI wasn't confident about any of these "
                            "merchants. You can categorize them manually "
                            "below."
                        )
                    else:
                        review = st.data_editor(
                            st.session_state.ai_suggestions,
                            column_config={
                                "Apply": st.column_config.CheckboxColumn(
                                    "Apply"
                                ),
                                "Merchant": st.column_config.TextColumn(
                                    "Merchant", disabled=True
                                ),
                                "Suggested category": st.column_config.TextColumn(
                                    "Suggested category (editable)"
                                ),
                                "Total spend": st.column_config.NumberColumn(
                                    "Total spend",
                                    format=f"{CUR}%.2f",
                                    disabled=True
                                ),
                                "Transactions": st.column_config.NumberColumn(
                                    "Transactions", disabled=True
                                ),
                            },
                            hide_index=True,
                            use_container_width=True,
                            key="ai_suggestion_editor"
                        )

                        if st.button(
                            "Apply selected",
                            type="primary",
                            key="ai_apply"
                        ):
                            existing = {
                                name.lower(): name
                                for name in st.session_state.categories
                            }

                            approved = {}

                            for _, row in review.iterrows():
                                category = str(
                                    row["Suggested category"]
                                ).strip()

                                if (
                                    row["Apply"]
                                    and category
                                    and category.lower() != "uncategorized"
                                ):
                                    approved[row["Merchant"]] = existing.get(
                                        category.lower(), category
                                    )

                            kept, total = acceptance(
                                st.session_state.ai_suggested, approved
                            )

                            st.session_state.ai_kept = (
                                st.session_state.get("ai_kept", 0) + kept
                            )
                            st.session_state.ai_total = (
                                st.session_state.get("ai_total", 0) + total
                            )

                            st.session_state.df = apply_suggestions(
                                st.session_state.df,
                                st.session_state.categories,
                                approved
                            )

                            save_json(
                                CATEGORY_FILE,
                                st.session_state.categories
                            )

                            st.session_state.pop("ai_suggestions", None)
                            st.session_state.pop("ai_suggested", None)

                            st.toast(
                                f"Applied {len(approved)} suggestion(s) and "
                                "learned new keywords ✅"
                            )

                            st.rerun()

            if st.session_state.get("ai_total", 0):
                st.caption(
                    "AI suggestions accepted unchanged this session: "
                    f"{st.session_state.ai_kept} of "
                    f"{st.session_state.ai_total} "
                    f"({st.session_state.ai_kept / st.session_state.ai_total:.0%})"
                )

        edited = st.data_editor(
            debits[
                ["Date", "Details", "Amount", "Category"]
            ],
            column_config={
                "Date": st.column_config.DateColumn(
                    "Date",
                    format="DD/MM/YYYY",
                    disabled=True
                ),
                "Details": st.column_config.TextColumn(
                    "Details",
                    disabled=True
                ),
                "Amount": st.column_config.NumberColumn(
                    "Amount",
                    format=f"{CUR}%.2f",
                    disabled=True
                ),
                "Category": st.column_config.SelectboxColumn(
                    "Category",
                    options=list(
                        st.session_state.categories.keys()
                    )
                ),
            },
            hide_index=True,
            use_container_width=True,
            key="editor"
        )

        c1, c2 = st.columns([1, 5])

        if c1.button(
            "Apply changes",
            type="primary"
        ):

            changed = 0

            for idx, row in edited.iterrows():

                if (
                    row["Category"]
                    != st.session_state.df.at[idx, "Category"]
                ):

                    st.session_state.df.at[
                        idx, "Category"
                    ] = row["Category"]

                    add_keyword(
                        row["Category"],
                        row["Details"]
                    )

                    changed += 1

            st.toast(
                f"Updated {changed} transaction(s) "
                "and learned new keywords ✅"
            )

            st.rerun()

        c2.download_button(
            "⬇️ Export CSV",
            debits.to_csv(index=False).encode(),
            "expenses.csv",
            "text/csv"
        )

    # =========================================================================
    # BUDGET TAB
    # =========================================================================

    with tab_budget:

        st.subheader("Monthly budgets")

        exp_cats = [
            c
            for c in st.session_state.categories
            if c != "Uncategorized"
        ]

        if not exp_cats:

            st.info(
                "Create a category in the Transactions tab first."
            )

        else:

            with st.expander(
                "⚙️ Set budgets",
                expanded=not st.session_state.budgets
            ):

                cols = st.columns(3)

                for i, c in enumerate(exp_cats):

                    st.session_state.budgets[c] = (
                        cols[i % 3].number_input(
                            c,
                            min_value=0.0,
                            step=500.0,
                            value=float(
                                st.session_state.budgets.get(c, 0.0)
                            ),
                            key=f"b_{c}"
                        )
                    )

                if st.button("Save budgets"):

                    save_json(
                        BUDGET_FILE,
                        st.session_state.budgets
                    )

                    st.toast("Budgets saved ✅")

            latest = df["Month"].max()

            st.caption(
                f"Tracking month: **{latest}**"
            )

            this_month = df[
                (df["Month"] == latest)
                & (df["Debit/Credit"] == "Debit")
            ]

            spent_by_cat = (
                this_month.groupby("Category")["Amount"]
                .sum()
            )

            for c, limit in st.session_state.budgets.items():

                if limit <= 0:
                    continue

                s = float(
                    spent_by_cat.get(c, 0.0)
                )

                pct = s / limit

                st.write(
                    f"**{c}** — {money(s)} / {money(limit)}"
                    + (
                        "  🚨 over budget"
                        if pct > 1
                        else ""
                    )
                )

                st.progress(
                    min(pct, 1.0)
                )

    # =========================================================================
    # INCOME TAB
    # =========================================================================

    with tab_income:

        st.subheader("Payment summary")

        st.metric(
            "Total Payments",
            money(credits["Amount"].sum())
        )

        st.dataframe(
            credits[
                ["Date", "Details", "Amount"]
            ],
            use_container_width=True,
            hide_index=True,
            column_config={
                "Date": st.column_config.DateColumn(
                    format="DD/MM/YYYY"
                ),
                "Amount": st.column_config.NumberColumn(
                    format=f"{CUR}%.2f"
                )
            }
        )

    # =========================================================================
    # AI COPILOT TAB
    # =========================================================================

    with tab_ai:

        st.subheader("🤖 FinPilot AI Copilot")

        st.write(
            "Ask questions about your spending, budgeting, "
            "saving, and financial literacy."
        )

        from finance_ai import (
            ask_finance_ai,
            quick_answer,
            QUICK_QUESTIONS,
            AIUnavailableError,
        )

        # Initialize chat history
        if "chat_history" not in st.session_state:
            st.session_state.chat_history = []

        # Clear conversation button
        col1, col2 = st.columns([5, 1])

        with col2:

            if st.button(
                "🗑️ Clear Chat",
                key="clear_finpilot_chat"
            ):

                st.session_state.chat_history = []

                st.rerun()

        # Instant answers: computed with pandas, no API quota used
        st.caption("⚡ Instant answers (always available, no AI quota used)")

        quick_columns = st.columns(len(QUICK_QUESTIONS))

        for quick_column, (quick_key, quick_label) in zip(
            quick_columns, QUICK_QUESTIONS.items()
        ):
            if quick_column.button(
                quick_label,
                key=f"quick_{quick_key}"
            ):
                st.session_state.chat_history.append(
                    {"role": "user", "content": quick_label}
                )
                st.session_state.chat_history.append(
                    {
                        "role": "assistant",
                        "content": quick_answer(df, quick_key)
                    }
                )
                st.rerun()

        # Display existing conversation
        for message in st.session_state.chat_history:

            with st.chat_message(message["role"]):
                st.markdown(message["content"])

        # Chat input
        question = st.chat_input(
            "Ask FinPilot about your finances..."
        )

        if question:

            # Display user message
            st.session_state.chat_history.append(
                {
                    "role": "user",
                    "content": question
                }
            )

            with st.chat_message("user"):
                st.markdown(question)

            # Generate AI response
            with st.chat_message("assistant"):

                with st.spinner(
                    "FinPilot is analyzing..."
                ):

                    try:

                        if (
                            st.session_state.get("ai_calls", 0)
                            >= MAX_AI_QUESTIONS
                        ):
                            raise AIUnavailableError(
                                "You've reached the AI question limit "
                                "for this session. Instant answers "
                                "still work, or refresh to start over.",
                                kind="quota"
                            )

                        result = ask_finance_ai(
                            df,
                            question,
                            return_trace=True
                        )

                        answer = result["response"]

                        if not result["cached"] and not result.get("direct"):
                            st.session_state.ai_calls = (
                                st.session_state.get("ai_calls", 0) + 1
                            )

                        st.markdown(answer)

                        st.session_state.chat_history.append(
                            {
                                "role": "assistant",
                                "content": answer
                            }
                        )

                    except Exception as e:

                        # Show a short, safe message. Raw API errors
                        # go to the server log only.
                        import logging
                        logging.getLogger(__name__).warning(
                            "AI copilot failure: %s",
                            getattr(e, "details", None) or e
                        )

                        guidance = None

                        if isinstance(e, AIUnavailableError):
                            error_message = f"⚠️ {e.user_message}"

                            if e.fallback_text:
                                guidance = (
                                    "**General guidance from the knowledge "
                                    "base** (retrieved without AI, so it "
                                    "is not tailored to your "
                                    "transactions):\n\n" + e.fallback_text
                                )
                        else:
                            error_message = (
                                "⚠️ Something went wrong while answering. "
                                "Please try again."
                            )

                        st.error(error_message)

                        if guidance:
                            st.markdown(guidance)

                        st.session_state.chat_history.append(
                            {
                                "role": "assistant",
                                "content": (
                                    error_message
                                    + ("\n\n" + guidance if guidance else "")
                                )
                            }
                        )


# ----------------------------------------------------------------------------
# Run application
# ----------------------------------------------------------------------------

main()
