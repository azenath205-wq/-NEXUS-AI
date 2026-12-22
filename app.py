
import io
import re
import requests
import pandas as pd
import plotly.express as px
import streamlit as st

# ==========================================
# NEXUS AI - INSTANT BUSINESS INTELLIGENCE
# ==========================================

st.set_page_config(
    page_title="NEXUS AI",
    page_icon="🤖",
    layout="wide"
)

THEMES = {
    "Purple Galaxy": "linear-gradient(135deg,#16002e,#3b0764,#111827)",
    "Midnight Blue": "linear-gradient(135deg,#020617,#172554,#0f172a)",
    "Ocean Blue": "linear-gradient(135deg,#042f2e,#075985,#0f172a)",
    "Carbon Black": "linear-gradient(135deg,#09090b,#27272a,#18181b)"
}

with st.sidebar:
    st.title("🤖 NEXUS AI")
    st.caption("Smart Business Intelligence")
    theme = st.selectbox("Background", list(THEMES.keys()))

    st.divider()
    st.caption("Instant Pandas Engine")
    st.caption("AI Model: Llama 3.2 1B")

st.markdown(
    f"""
    <style>
    .stApp {{
        background: {THEMES[theme]};
    }}
    [data-testid="stSidebar"] {{
        background: rgba(5,10,25,.92);
    }}
    [data-testid="stMetric"] {{
        background: rgba(255,255,255,.08);
        padding: 15px;
        border-radius: 14px;
        border: 1px solid rgba(255,255,255,.14);
    }}
    </style>
    """,
    unsafe_allow_html=True
)

# ==========================================
# AI FUNCTION
# ==========================================

def ask_ai(prompt, tokens=120):
    try:
        response = requests.post(
            "http://localhost:11434/api/generate",
            json={
                "model": "llama3.2:1b",
                "prompt": prompt,
                "stream": False,
                "keep_alive": "10m",
                "options": {
                    "temperature": 0.2,
                    "num_predict": tokens,
                    "num_ctx": 2048
                }
            },
            timeout=(5, 60)
        )
        response.raise_for_status()
        return response.json().get("response", "No AI response.")

    except requests.exceptions.ConnectionError:
        return "Ollama is not running. Start it using: ollama serve"

    except requests.exceptions.Timeout:
        return "AI response timed out. Try a shorter question."

    except Exception as e:
        return f"AI error: {e}"


# ==========================================
# INSTANT ANSWER ENGINE
# ==========================================

def normalize(value):
    return re.sub(r"[^a-z0-9 ]", " ", str(value).lower()).strip()


def find_metric(question, numeric_cols):
    q = normalize(question)

    # Match actual dataset column names
    for col in numeric_cols:
        name = normalize(col)
        if name and name in q:
            return col

    # Common business metric aliases
    aliases = {
        "sales": ["sales", "revenue", "turnover"],
        "profit": ["profit", "earnings", "net income"],
        "quantity": ["quantity", "units", "volume"],
        "discount": ["discount"],
        "price": ["price", "amount", "cost"]
    }

    for key, words in aliases.items():
        if any(word in q for word in words):
            for col in numeric_cols:
                if key in normalize(col):
                    return col

    return None


def find_category(question, category_cols):
    q = normalize(question)

    # Match explicit dataset columns
    for col in category_cols:
        name = normalize(col)
        if name and name in q:
            return col

    # Common business category names
    aliases = {
        "product": ["product name", "product", "item"],
        "customer": ["customer name", "customer", "client"],
        "category": ["category"],
        "region": ["region", "area", "location"],
        "segment": ["segment"],
        "city": ["city"],
        "state": ["state"],
        "country": ["country"]
    }

    for key, words in aliases.items():
        if any(word in q for word in words):
            for col in category_cols:
                if key in normalize(col):
                    return col

    return None


def instant_answer(df, question):
    q = normalize(question)
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    category_cols = df.select_dtypes(
        include=["object", "category"]
    ).columns.tolist()

    if any(x in q for x in ["how many rows", "total rows", "row count", "number of records"]):
        return f"Your dataset contains **{len(df):,} rows**."

    if any(x in q for x in ["how many columns", "total columns", "column count"]):
        return f"Your dataset contains **{len(df.columns)} columns**."

    if "list columns" in q or "column names" in q or "what columns" in q:
        return "Dataset columns:\n\n" + "\n".join(
            f"- {col}" for col in df.columns
        )

    metric = find_metric(question, numeric_cols)
    category = find_category(question, category_cols)

    # Choose a likely metric for a simple "top products" question
    if metric is None and numeric_cols:
        for preferred in ["sales", "revenue", "profit"]:
            matches = [
                c for c in numeric_cols
                if preferred in normalize(c)
            ]
            if matches:
                metric = matches[0]
                break

    if metric is None and len(numeric_cols) == 1:
        metric = numeric_cols[0]

    if metric is not None:
        is_top = any(x in q for x in ["top", "highest", "maximum", "maximum", "best", "most"])
        is_low = any(x in q for x in ["lowest", "minimum", "least", "smallest"])

        # Group-wise results: top products, customers, categories etc.
        if category is not None and (is_top or is_low):
            grouped = (
                df.groupby(category, dropna=False)[metric]
                .sum()
                .sort_values(ascending=is_low)
            )

            if grouped.empty:
                return "No usable values found."

            n_match = re.search(r"\btop\s+(\d+)\b", q)
            limit = min(int(n_match.group(1)), 20) if n_match else 5

            if is_top and not is_low:
                result = grouped.head(limit)
                title = f"Top {len(result)} {category} by {metric}"
            else:
                result = grouped.head(limit)
                title = f"Lowest {len(result)} {category} by {metric}"

            lines = [
                f"**{title}**",
                ""
            ]

            for name, value in result.items():
                lines.append(f"- **{name}**: {value:,.2f}")

            return "\n".join(lines)

        # Highest/lowest individual record
        if is_top or is_low:
            index = df[metric].idxmin() if is_low else df[metric].idxmax()
            row = df.loc[index]

            details = [
                f"**{metric}: {row[metric]:,.2f}**"
            ]

            for col in category_cols[:4]:
                details.append(f"- {col}: {row[col]}")

            return "\n".join(details)

        # Total / sum
        if any(x in q for x in ["total", "sum", "overall", "how much"]):
            return f"Total **{metric}**: **{df[metric].sum():,.2f}**"

        # Average
        if any(x in q for x in ["average", "avg", "mean"]):
            return f"Average **{metric}**: **{df[metric].mean():,.2f}**"

        # Count
        if "count" in q:
            return f"Non-empty **{metric}** values: **{df[metric].count():,}**"

    return None


# ==========================================
# DATA CONTEXT FOR AI
# ==========================================

def build_context(df):
    numeric = df.select_dtypes(include="number").columns.tolist()

    parts = [
        f"Rows: {len(df)}",
        f"Columns: {list(df.columns)}",
        f"Sample data:\n{df.head(5).to_string(index=False)}"
    ]

    if numeric:
        parts.append(
            "Numeric summary:\n" +
            df[numeric].describe().round(2).to_string()
        )

    return "\n\n".join(parts)[:6000]


# ==========================================
# HEADER
# ==========================================

st.title("🤖 NEXUS AI")
st.subheader("Advanced Business Intelligence Platform")
st.caption("Analyze data. Discover insights. Make smarter decisions.")

st.divider()

# ==========================================
# FILE UPLOAD
# ==========================================

uploaded_file = st.file_uploader(
    "📂 Upload CSV or Excel Dataset",
    type=["csv", "xlsx", "xls"]
)

if uploaded_file is None:
    st.info("Upload your business dataset to start.")
    st.stop()

try:
    file_bytes = uploaded_file.getvalue()

    if uploaded_file.name.lower().endswith(".csv"):
        raw_df = pd.read_csv(io.BytesIO(file_bytes))
    else:
        raw_df = pd.read_excel(io.BytesIO(file_bytes))

except Exception as e:
    st.error(f"File error: {e}")
    st.stop()

if raw_df.empty:
    st.error("Dataset is empty.")
    st.stop()

# ==========================================
# CLEAN DATA
# ==========================================

clean_df = raw_df.copy()

missing_count = int(clean_df.isna().sum().sum())
duplicate_count = int(clean_df.duplicated().sum())

clean_df = clean_df.drop_duplicates()

for col in clean_df.columns:
    if pd.api.types.is_numeric_dtype(clean_df[col]):
        median = clean_df[col].median()
        if pd.notna(median):
            clean_df[col] = clean_df[col].fillna(median)
    else:
        modes = clean_df[col].mode(dropna=True)
        fill = modes.iloc[0] if not modes.empty else "Unknown"
        clean_df[col] = clean_df[col].fillna(fill)

# ==========================================
# DASHBOARD
# ==========================================

st.header("📊 Business Dashboard")

c1, c2, c3, c4 = st.columns(4)

c1.metric("Total Rows", f"{len(clean_df):,}")
c2.metric("Total Columns", len(clean_df.columns))
c3.metric("Duplicates Removed", duplicate_count)
c4.metric("Missing Values Fixed", missing_count)

numeric_cols = clean_df.select_dtypes(include="number").columns.tolist()
category_cols = clean_df.select_dtypes(
    include=["object", "category"]
).columns.tolist()

# ==========================================
# BUSINESS METRICS
# ==========================================

sales_col = next(
    (c for c in numeric_cols if "sales" in normalize(c) or "revenue" in normalize(c)),
    None
)

profit_col = next(
    (c for c in numeric_cols if "profit" in normalize(c)),
    None
)

if sales_col or profit_col:
    st.subheader("💰 Business Performance")
    metrics = st.columns(2)

    if sales_col:
        metrics[0].metric(
            "Total Sales",
            f"{clean_df[sales_col].sum():,.2f}"
        )

    if profit_col:
        metrics[1].metric(
            "Total Profit",
            f"{clean_df[profit_col].sum():,.2f}"
        )

# ==========================================
# CHARTS
# ==========================================

st.divider()
st.header("📈 Visual Analytics")

if numeric_cols:
    selected_numeric = st.selectbox(
        "Choose numeric column",
        numeric_cols
    )

    fig = px.histogram(
        clean_df,
        x=selected_numeric,
        title=f"{selected_numeric} Distribution",
        template="plotly_dark"
    )

    st.plotly_chart(fig, use_container_width=True)

if category_cols and numeric_cols:
    left, right = st.columns(2)

    with left:
        selected_category = st.selectbox(
            "Choose category",
            category_cols
        )

    with right:
        selected_value = st.selectbox(
            "Choose metric",
            numeric_cols
        )

    chart_data = (
        clean_df.groupby(selected_category)[selected_value]
        .sum()
        .nlargest(10)
        .reset_index()
    )

    fig2 = px.bar(
        chart_data,
        x=selected_category,
        y=selected_value,
        title=f"Top 10 {selected_category}",
        template="plotly_dark"
    )

    st.plotly_chart(fig2, use_container_width=True)

# ==========================================
# AI BUSINESS INSIGHTS
# ==========================================

st.divider()
st.header("🧠 AI Business Insights")

if st.button("✨ Generate AI Business Insights", type="primary"):
    prompt = f"""
You are NEXUS AI, a business analyst.

Analyze this dataset:
{build_context(clean_df)}

Give:
1. Three important findings.
2. Business problems.
3. Three improvement suggestions.

Use only the provided facts. Do not invent numbers.
Keep the answer concise.
"""

    with st.spinner("AI analyzing..."):
        insight = ask_ai(prompt, 150)

    st.markdown(insight)

# ==========================================

# ==========================================
# VISIBLE NEXUS AI CHAT
# ==========================================

st.divider()
st.header("💬 NEXUS AI - CHAT WITH DATASET")
st.caption("Ask questions and get instant business answers.")

if "nexus_chat" not in st.session_state:
    st.session_state.nexus_chat = []

with st.form("nexus_chat_form", clear_on_submit=True):
    question = st.text_input(
        "Ask NEXUS AI",
        placeholder="Example: Which category has the highest sales?"
    )
    submitted = st.form_submit_button("🚀 ASK NEXUS AI")

if submitted and question.strip():
    st.session_state.nexus_chat.append(
        {"role": "user", "content": question}
    )

    instant = instant_answer(clean_df, question)

    if instant is not None:
        answer = instant
    else:
        prompt = f"""
You are NEXUS AI, a business data analyst.
Dataset:
{build_context(clean_df)}

Question: {question}

Answer using only dataset facts. Do not invent numbers.
Keep the answer short and useful.
"""
        with st.spinner("NEXUS AI thinking..."):
            answer = ask_ai(prompt, 100)

    st.session_state.nexus_chat.append(
        {"role": "assistant", "content": answer}
    )
    st.rerun()

for item in st.session_state.nexus_chat:
    with st.chat_message(item["role"]):
        st.markdown(item["content"])

if st.session_state.nexus_chat:
    if st.button("🗑️ Clear Chat"):
        st.session_state.nexus_chat = []
        st.rerun()

# DATA PREVIEW
# ==========================================

with st.expander("📋 View Dataset"):
    st.dataframe(clean_df, use_container_width=True)

# ==========================================
# DOWNLOAD
# ==========================================

st.divider()
st.header("📥 Download Cleaned Data")

st.download_button(
    "⬇️ Download Cleaned CSV",
    data=clean_df.to_csv(index=False).encode("utf-8"),
    file_name="nexus_cleaned_data.csv",
    mime="text/csv"
)

st.success("NEXUS AI is ready!")
st.caption("NEXUS AI | Smart Data. Smarter Decisions.")
