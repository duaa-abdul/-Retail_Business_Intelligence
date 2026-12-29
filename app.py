import os
import json
import pandas as pd
import streamlit as st

# Windows OpenBLAS threading fix (optional safety)
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

from src.task3_agents import MultiAgentSystem

st.set_page_config(
    page_title="Retail BI System — AI Hackathon",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# --- CUSTOM DARK THEME CSS (SLATE + BLUE-TEAL) ---
st.markdown("""
<style>
    /* Deep slate/midnight background */
    .stApp {
        background: radial-gradient(circle at top left, #132238 0%, #0b1220 48%, #070b14 100%);
        color: #e2e8f0;
    }

    /* Fix headings & labels contrast */
    h1, h2, h3, h4, .section-title, label, .stMarkdown p {
        color: #f1f5f9 !important;
    }
    .stCaption, [data-testid="stCaptionContainer"] {
        color: #94a3b8 !important;
    }

    /* Hero Header Card (Decent Slate-to-Teal) */
    .hero-card {
        background: linear-gradient(120deg, #0f172a 0%, #1e3a5f 55%, #0e7490 100%);
        border: 1px solid rgba(56, 189, 248, 0.25);
        padding: 1.8rem 2.2rem;
        border-radius: 18px;
        color: #f8fafc;
        box-shadow: 0 12px 30px rgba(0, 0, 0, 0.45);
        margin-bottom: 1.5rem;
    }
    .hero-card h1 {
        color: #ffffff !important;
        margin: 0;
        font-size: 2.1rem;
        font-weight: 800;
        letter-spacing: -0.5px;
    }
    .hero-card p {
        color: #bae6fd !important;
        margin: 0.4rem 0 0 0;
        font-size: 1.05rem;
    }
    .badge {
        display: inline-block;
        background: rgba(15, 23, 42, 0.5);
        border: 1px solid rgba(125, 211, 252, 0.3);
        color: #f0f9ff;
        padding: 4px 12px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        margin-top: 0.8rem;
        margin-right: 6px;
    }

    /* Dark Metric Cards */
    div[data-testid="stMetric"] {
        background: #0f172a;
        border: 1px solid #1e293b;
        padding: 1rem 1.2rem;
        border-radius: 14px;
        border-left: 5px solid #0ea5e9;
        box-shadow: 0 6px 18px rgba(0, 0, 0, 0.35);
    }
    div[data-testid="stMetric"] label {
        color: #94a3b8 !important;
        font-weight: 600;
    }
    div[data-testid="stMetric"] div[data-testid="stMetricValue"] {
        color: #f8fafc !important;
        font-weight: 800;
    }

    /* Inputs & Selectbox */
    div[data-baseweb="select"] > div,
    div[data-baseweb="input"] > div,
    input[type="text"] {
        background-color: #0f172a !important;
        color: #f8fafc !important;
        border-color: #334155 !important;
    }

    /* Styled Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background: #0f172a;
        border: 1px solid #1e293b;
        padding: 6px;
        border-radius: 14px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 10px;
        padding: 10px 18px;
        font-weight: 600;
        color: #cbd5e1 !important;
        background: transparent;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(90deg, #1d4ed8, #0891b2) !important;
        color: #ffffff !important;
    }

    /* Answer & Recommendation Cards */
    .answer-card {
        background: #0f172a;
        border: 1px solid #1e293b;
        border-radius: 14px;
        padding: 1.1rem 1.3rem;
        border-left: 5px solid #14b8a6;
        box-shadow: 0 6px 18px rgba(0, 0, 0, 0.35);
        margin-bottom: 1rem;
        color: #e2e8f0;
    }
    .rec-card {
        background: linear-gradient(90deg, rgba(20, 184, 166, 0.14) 0%, rgba(14, 165, 233, 0.12) 100%);
        border: 1px solid rgba(45, 212, 191, 0.32);
        border-left: 5px solid #2dd4bf;
        border-radius: 14px;
        padding: 1rem 1.3rem;
        margin: 1rem 0;
        color: #f0fdfa;
    }
    .section-title {
        color: #f8fafc !important;
        font-weight: 700;
        margin-bottom: 0.4rem;
    }

    /* Primary Button */
    button[kind="primary"] {
        background: linear-gradient(90deg, #1d4ed8, #0891b2) !important;
        border: none !important;
        color: #ffffff !important;
        font-weight: 700 !important;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_system():
    return MultiAgentSystem(data_dir="data", out_dir="outputs")


system = load_system()
analytics = system.analytics

# --- HERO HEADER ---
st.markdown("""
<div class="hero-card">
    <h1>📊 Retail Business Intelligence System</h1>
    <p>AI-powered Sales Analytics • Review Classification • RAG Policy Search • Multi-Agent Recommendations</p>
    <span class="badge">🤖 Multi-Agent AI</span>
    <span class="badge">📈 Live KPIs</span>
    <span class="badge">🏷️ NLP Reviews</span>
    <span class="badge">📚 Verified RAG</span>
</div>
""", unsafe_allow_html=True)

# --- TABS ---
tab1, tab2, tab3, tab4 = st.tabs([
    "🤖 Multi-Agent Q&A",
    "📈 Sales Dashboard",
    "🏷️ Review Classification",
    "📚 Policy Search (RAG)",
])

# --- TAB 1: MULTI-AGENT Q&A ---
with tab1:
    st.markdown('<h3 class="section-title">Ask the Manager Agent</h3>', unsafe_allow_html=True)
    sample_queries = [
        "What is the total revenue of the company?",
        "Which product generated the highest revenue?",
        "Which city has the highest sales?",
        "Which product has the highest defect complaint rate?",
        "What is the company's return policy?",
        "What is the warranty period for earbuds?",
        "Can a customer return an opened product?",
        "Which products should management investigate first?",
        "Analyze customer complaints and recommend improvements.",
        "Generate an overall business performance summary.",
    ]

    selected_sample = st.selectbox(
        "Quick Sample Queries (optional):",
        ["-- Type your own question --"] + sample_queries,
    )

    if selected_sample == "-- Type your own question --":
        user_query = st.text_input(
            "Enter your question:",
            placeholder="e.g., What is the warranty period for earbuds?",
        )
    else:
        user_query = selected_sample

    if st.button("Ask AI Agents 🚀", type="primary") and user_query.strip():
        with st.spinner("Agents are analyzing data and policies..."):
            result = system.manager_agent(user_query.strip())

        recs = result.get("recommendation_agent", [])
        if recs:
            rec_html = "".join([f"<li>{r}</li>" for r in recs])
            st.markdown(f"""
            <div class="rec-card">
                <strong>💡 Recommendations:</strong>
                <ul style="margin: 0.4rem 0 0 1.2rem;">{rec_html}</ul>
            </div>
            """, unsafe_allow_html=True)

        col_a, col_b = st.columns(2)
        with col_a:
            if result.get("data_analyst_agent"):
                st.markdown("#### 📊 Data Analyst Agent")
                st.json(result["data_analyst_agent"])
            if result.get("classification_agent"):
                st.markdown("#### 🏷️ Classification Agent")
                st.json(result["classification_agent"])

        with col_b:
            st.markdown("#### 📚 Knowledge Agent (RAG)")
            rag_out = result.get("knowledge_agent", {})
            st.markdown(f"""
            <div class="answer-card">
                {rag_out.get("answer", "N/A")}
            </div>
            """, unsafe_allow_html=True)
            if rag_out.get("citations"):
                st.caption(f"📎 Sources: {', '.join(rag_out['citations'])}")

        with st.expander("View Raw JSON Response"):
            st.code(json.dumps(result, indent=2, ensure_ascii=False), language="json")

# --- TAB 2: SALES DASHBOARD ---
with tab2:
    st.markdown('<h3 class="section-title">Completed Orders Overview</h3>', unsafe_allow_html=True)
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Completed Revenue", f"PKR {analytics['total_completed_revenue_pkr']:,.0f}")
    k2.metric("Completed Orders", f"{analytics['completed_orders_count']:,}")
    k3.metric("Duplicates Removed", analytics["duplicates_removed"])
    top_city = analytics["city_sales"][0]
    k4.metric("Top City", f"{top_city['city']} (PKR {top_city['revenue']:,.0f})")

    st.write("")
    if os.path.exists("outputs/dashboard.png"):
        st.image(
            "outputs/dashboard.png",
            caption="Sales & Feedback Dashboard",
            use_container_width=True,
        )

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### 🏆 Top 5 Products by Revenue")
        st.dataframe(pd.DataFrame(analytics["top_5_products"]), use_container_width=True)
    with c2:
        st.markdown("#### 🌆 City-wise Revenue")
        st.dataframe(pd.DataFrame(analytics["city_sales"]), use_container_width=True)

    if os.path.exists("outputs/architecture.png"):
        with st.expander("🏗️ System Architecture Diagram"):
            st.image("outputs/architecture.png", use_container_width=True)

# --- TAB 3: REVIEW CLASSIFICATION ---
with tab3:
    st.markdown('<h3 class="section-title">Customer Feedback Classification (1,200 Reviews)</h3>', unsafe_allow_html=True)
    st.info(f"**Most Common Complaint Category:** {analytics['most_common_complaint']}")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### ⚠️ Defect Complaint Rate by Product")
        st.dataframe(pd.DataFrame(analytics["defect_by_product"]), use_container_width=True)
    with col2:
        st.markdown("#### 📊 Predicted Label Distribution")
        lbl_df = pd.DataFrame(
            list(analytics["label_counts"].items()),
            columns=["Category", "Count"],
        )
        st.bar_chart(lbl_df.set_index("Category"), color="#0ea5e9")

    if os.path.exists("outputs/predictions.csv"):
        st.markdown("#### 📄 Preview `outputs/predictions.csv`")
        preds_df = pd.read_csv("outputs/predictions.csv")
        st.dataframe(preds_df.head(50), use_container_width=True)
        st.download_button(
            "⬇️ Download predictions.csv",
            data=preds_df.to_csv(index=False).encode("utf-8"),
            file_name="predictions.csv",
            mime="text/csv",
        )

# --- TAB 4: POLICY SEARCH (RAG) ---
with tab4:
    st.markdown('<h3 class="section-title">Search Company Policies (Knowledge_Base)</h3>', unsafe_allow_html=True)
    rag_q = st.text_input(
        "Ask a policy question:",
        placeholder="e.g., How many days for approved refunds?",
    )
    if st.button("Search Policies 🔍", type="primary") and rag_q.strip():
        res = system.knowledge_agent(rag_q.strip())
        st.markdown("#### Answer")
        st.markdown(f"""
        <div class="answer-card">
            {res.get("answer", "")}
        </div>
        """, unsafe_allow_html=True)
        st.caption(
            f"Mode: `{res.get('mode', 'rag')}` | Citations: {', '.join(res.get('citations', [])) or 'None'}"
        )