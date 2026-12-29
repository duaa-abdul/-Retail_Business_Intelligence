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

# --- CUSTOM COLORFUL CSS ---
st.markdown("""
<style>
    /* Soft gradient page background */
    .stApp {
        background: linear-gradient(135deg, #f5f7ff 0%, #eef9f6 50%, #fef6fb 100%);
    }

    /* Hero Header Card */
    .hero-card {
        background: linear-gradient(120deg, #4f46e5 0%, #7c3aed 45%, #ec4899 100%);
        padding: 1.8rem 2.2rem;
        border-radius: 18px;
        color: white;
        box-shadow: 0 10px 25px rgba(79, 70, 229, 0.25);
        margin-bottom: 1.5rem;
    }
    .hero-card h1 {
        color: white !important;
        margin: 0;
        font-size: 2.1rem;
        font-weight: 800;
        letter-spacing: -0.5px;
    }
    .hero-card p {
        color: rgba(255, 255, 255, 0.92);
        margin: 0.4rem 0 0 0;
        font-size: 1.05rem;
    }
    .badge {
        display: inline-block;
        background: rgba(255, 255, 255, 0.22);
        color: #ffffff;
        padding: 4px 12px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        margin-top: 0.8rem;
        margin-right: 6px;
        backdrop-filter: blur(4px);
    }

    /* Colorful Metric Cards */
    div[data-testid="stMetric"] {
        background: white;
        padding: 1rem 1.2rem;
        border-radius: 14px;
        border-left: 5px solid #6366f1;
        box-shadow: 0 4px 14px rgba(15, 23, 42, 0.06);
    }
    div[data-testid="stMetric"] label {
        color: #475569 !important;
        font-weight: 600;
    }
    div[data-testid="stMetric"] div[data-testid="stMetricValue"] {
        color: #1e293b !important;
        font-weight: 800;
    }

    /* Styled Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background: rgba(255, 255, 255, 0.75);
        padding: 6px;
        border-radius: 14px;
        box-shadow: 0 2px 10px rgba(15, 23, 42, 0.05);
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 10px;
        padding: 10px 18px;
        font-weight: 600;
        color: #334155;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(90deg, #4f46e5, #7c3aed) !important;
        color: white !important;
    }

    /* Info / Answer Cards */
    .answer-card {
        background: white;
        border-radius: 14px;
        padding: 1.1rem 1.3rem;
        border-left: 5px solid #10b981;
        box-shadow: 0 4px 14px rgba(15, 23, 42, 0.05);
        margin-bottom: 1rem;
    }
    .rec-card {
        background: linear-gradient(90deg, #ecfdf5 0%, #f0f9ff 100%);
        border: 1px solid #a7f3d0;
        border-left: 5px solid #059669;
        border-radius: 14px;
        padding: 1rem 1.3rem;
        margin: 1rem 0;
        color: #064e3b;
    }
    .section-title {
        color: #1e293b;
        font-weight: 700;
        margin-bottom: 0.4rem;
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
        st.bar_chart(lbl_df.set_index("Category"), color="#7c3aed")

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