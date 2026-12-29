import os
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


def load_examples(examples_path: str) -> pd.DataFrame:
    if not os.path.exists(examples_path):
        raise FileNotFoundError(f"Missing examples.csv at {examples_path}")
    df = pd.read_csv(examples_path)
    required = {"review_text", "label"}
    if not required.issubset(df.columns):
        raise ValueError(f"examples.csv must contain columns {required}")
    return df.dropna(subset=["review_text", "label"]).copy()


def train_classifier(examples_df: pd.DataFrame) -> Pipeline:
    model = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                ngram_range=(1, 2),
                stop_words="english",
                sublinear_tf=True,
            ),
        ),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ])
    model.fit(examples_df["review_text"].astype(str), examples_df["label"].astype(str))
    return model


def run_task1(data_dir: str = "data", out_dir: str = "outputs") -> dict:
    os.makedirs(out_dir, exist_ok=True)

    orders = pd.read_csv(os.path.join(data_dir, "orders.csv"))
    products = pd.read_csv(os.path.join(data_dir, "products.csv"))
    reviews = pd.read_csv(os.path.join(data_dir, "reviews.csv"))
    examples_df = load_examples(os.path.join(data_dir, "examples.csv"))

    # 1. Missing values & duplicates handling
    missing_before = {
        "orders": orders.isna().sum().to_dict(),
        "products": products.isna().sum().to_dict(),
        "reviews": reviews.isna().sum().to_dict(),
    }
    duplicates_removed = int(orders.duplicated().sum())
    orders_clean = orders.drop_duplicates().copy()
    orders_clean = orders_clean.dropna(subset=["order_id", "product_id", "units", "discount_pct", "status"])
    orders_clean["order_date"] = pd.to_datetime(orders_clean["order_date"], errors="coerce")
    orders_clean["month"] = orders_clean["order_date"].dt.to_period("M").astype(str)
    orders_clean["city"] = orders_clean["city"].fillna("Unknown").astype(str).str.strip()
    orders_clean["channel"] = orders_clean["channel"].fillna("Unknown").astype(str).str.strip()
    orders_clean["status"] = orders_clean["status"].fillna("Unknown").astype(str).str.strip()

    products_clean = products.drop_duplicates(subset=["product_id"]).copy()
    reviews_clean = reviews.drop_duplicates(subset=["review_id"]).dropna(subset=["review_text"]).copy()

    # 2. Revenue calculation (Completed orders only per README)
    df = orders_clean.merge(products_clean, on="product_id", how="left")
    df["revenue"] = df["units"] * df["price_pkr"] * (1.0 - df["discount_pct"] / 100.0)

    completed_df = df[df["status"].str.lower() == "completed"].copy()
    total_completed_revenue = float(completed_df["revenue"].sum())

    top_5_products = (
        completed_df.groupby(["product_id", "product_name", "category"], as_index=False)
        .agg(orders=("order_id", "count"), units=("units", "sum"), revenue=("revenue", "sum"))
        .sort_values("revenue", ascending=False)
        .head(5)
    )

    monthly_sales = (
        completed_df.groupby("month", as_index=False)
        .agg(orders=("order_id", "count"), units=("units", "sum"), revenue=("revenue", "sum"))
        .sort_values("month")
    )

    city_sales = (
        completed_df.groupby("city", as_index=False)
        .agg(orders=("order_id", "count"), units=("units", "sum"), revenue=("revenue", "sum"))
        .sort_values("revenue", ascending=False)
    )

    channel_sales = (
        completed_df.groupby("channel", as_index=False)
        .agg(orders=("order_id", "count"), units=("units", "sum"), revenue=("revenue", "sum"))
        .sort_values("revenue", ascending=False)
    )

    status_summary = (
        orders_clean.groupby("status", as_index=False)
        .agg(orders=("order_id", "count"), units=("units", "sum"))
        .sort_values("orders", ascending=False)
    )

    # 3. Review classification (examples.csv used for fitting only; evaluation saved to predictions.csv)
    clf = train_classifier(examples_df)
    reviews_clean["predicted_label"] = clf.predict(reviews_clean["review_text"].astype(str))
    reviews_clean[["review_id", "predicted_label"]].to_csv(
        os.path.join(out_dir, "predictions.csv"), index=False
    )

    rev_merged = (
        reviews_clean.merge(orders_clean[["order_id", "product_id", "city", "status"]], on="order_id", how="left")
        .merge(products_clean[["product_id", "product_name", "category"]], on="product_id", how="left")
    )

    label_counts = reviews_clean["predicted_label"].value_counts().to_dict()
    complaints_only = reviews_clean[reviews_clean["predicted_label"] != "Positive Feedback"]
    most_common_complaint = (
        complaints_only["predicted_label"].value_counts().index[0]
        if len(complaints_only) > 0
        else "None"
    )

    defect_by_product = (
        rev_merged.groupby(["product_id", "product_name", "category"], as_index=False)
        .agg(
            total_reviews=("review_id", "count"),
            defect_reviews=("predicted_label", lambda s: int((s == "Product Defect").sum())),
        )
    )
    defect_by_product["defect_rate_pct"] = (
        defect_by_product["defect_reviews"] / defect_by_product["total_reviews"].clip(lower=1) * 100.0
    ).round(2)
    defect_by_product = defect_by_product.sort_values(
        ["defect_rate_pct", "defect_reviews"], ascending=False
    )

    category_feedback = pd.crosstab(
        rev_merged["category"].fillna("Unknown"),
        rev_merged["predicted_label"],
    )
    category_feedback.to_csv(os.path.join(out_dir, "category_feedback_summary.csv"))

    # 4. Dashboard visualization
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))

    axes[0, 0].plot(monthly_sales["month"], monthly_sales["revenue"] / 1e6, marker="o", linewidth=2)
    axes[0, 0].set_title("Monthly Completed Revenue (PKR M)")
    axes[0, 0].tick_params(axis="x", rotation=25)

    top5_plot = top_5_products.sort_values("revenue", ascending=True)
    axes[0, 1].barh(top5_plot["product_name"], top5_plot["revenue"] / 1e6)
    axes[0, 1].set_title("Top 5 Products by Revenue (PKR M)")

    city_plot = city_sales.sort_values("revenue", ascending=True)
    axes[0, 2].barh(city_plot["city"], city_plot["revenue"] / 1e6)
    axes[0, 2].set_title("City-wise Completed Revenue (PKR M)")

    axes[1, 0].bar(channel_sales["channel"], channel_sales["revenue"] / 1e6)
    axes[1, 0].set_title("Online vs Store Revenue (PKR M)")

    lbl_series = reviews_clean["predicted_label"].value_counts()
    axes[1, 1].bar(lbl_series.index, lbl_series.values)
    axes[1, 1].set_title("Review Classification Counts")
    axes[1, 1].tick_params(axis="x", rotation=20)

    def_plot = defect_by_product.sort_values("defect_rate_pct", ascending=True).tail(8)
    axes[1, 2].barh(def_plot["product_name"], def_plot["defect_rate_pct"])
    axes[1, 2].set_title("Highest Defect Complaint Rates (%)")

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "dashboard.png"), dpi=150)
    plt.close()

    # 5. Architecture diagram
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.axis("off")
    boxes = [
        (0.03, 0.55, 0.22, 0.30, "Data & Knowledge_Base\norders, products, reviews,\nexamples, 6 policy .txt"),
        (0.35, 0.62, 0.26, 0.24, "Task 1: Analytics & ML\nCleaning, EDA, TF-IDF+LogReg\n-> predictions.csv"),
        (0.35, 0.20, 0.26, 0.24, "Task 2: RAG & Vector Store\nChunking, TF-IDF/Gemini Vectors\n-> Citations & Fallback"),
        (0.70, 0.38, 0.27, 0.34, "Task 3: Multi-Agent System\nManager, Analyst, Classifier,\nKnowledge, Recommender"),
    ]
    for x, y, w, h, text in boxes:
        rect = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02", fc="#eef4ff", ec="#1f4e78", lw=2)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=9.5, fontweight="bold")
    ax.annotate("", xy=(0.34, 0.74), xytext=(0.26, 0.70), arrowprops=dict(arrowstyle="->", lw=2))
    ax.annotate("", xy=(0.34, 0.32), xytext=(0.26, 0.62), arrowprops=dict(arrowstyle="->", lw=2))
    ax.annotate("", xy=(0.69, 0.58), xytext=(0.62, 0.74), arrowprops=dict(arrowstyle="->", lw=2))
    ax.annotate("", xy=(0.69, 0.50), xytext=(0.62, 0.32), arrowprops=dict(arrowstyle="->", lw=2))
    ax.set_title("Retail Business Intelligence System Architecture", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "architecture.png"), dpi=150)
    plt.close()

    return {
        "missing_before": missing_before,
        "duplicates_removed": duplicates_removed,
        "clean_orders_count": int(len(orders_clean)),
        "completed_orders_count": int(len(completed_df)),
        "total_completed_revenue_pkr": round(total_completed_revenue, 2),
        "top_5_products": top_5_products.to_dict(orient="records"),
        "monthly_sales": monthly_sales.to_dict(orient="records"),
        "city_sales": city_sales.to_dict(orient="records"),
        "channel_sales": channel_sales.to_dict(orient="records"),
        "status_summary": status_summary.to_dict(orient="records"),
        "label_counts": label_counts,
        "most_common_complaint": most_common_complaint,
        "defect_by_product": defect_by_product.to_dict(orient="records"),
        "category_feedback": category_feedback.to_dict(orient="index"),
    }