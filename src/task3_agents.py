from src.task1_analytics import run_task1
from src.task2_rag import VectorRAGStore


class MultiAgentSystem:
    def __init__(self, data_dir: str = "data", out_dir: str = "outputs"):
        self.analytics = run_task1(data_dir=data_dir, out_dir=out_dir)
        self.rag = VectorRAGStore(
            kb_dir=f"{data_dir}/Knowledge_Base",
            store_dir=f"{out_dir}/vector_store",
        )

    def data_analyst_agent(self) -> dict:
        top5 = self.analytics["top_5_products"]
        top_city = self.analytics["city_sales"][0]
        return {
            "total_completed_revenue_pkr": self.analytics["total_completed_revenue_pkr"],
            "completed_orders_count": self.analytics["completed_orders_count"],
            "top_product": top5[0] if top5 else {},
            "top_5_products": top5,
            "top_city": top_city,
            "monthly_sales": self.analytics["monthly_sales"],
            "channel_sales": self.analytics["channel_sales"],
            "status_summary": self.analytics["status_summary"],
        }

    def classification_agent(self) -> dict:
        defects = self.analytics["defect_by_product"]
        return {
            "label_counts": self.analytics["label_counts"],
            "most_common_complaint": self.analytics["most_common_complaint"],
            "highest_defect_products": defects[:3],
            "category_feedback": self.analytics["category_feedback"],
        }

    def knowledge_agent(self, query: str) -> dict:
        return self.rag.answer(query)

    def recommendation_agent(self, query: str, analyst: dict, classification: dict, rag_res: dict) -> list:
        q = query.lower()
        defects = classification.get("highest_defect_products") or self.analytics["defect_by_product"][:3]
        top_def = defects[0]
        top_prod = analyst.get("top_product") or self.analytics["top_5_products"][0]
        top_city = analyst.get("top_city") or self.analytics["city_sales"][0]
        recs = []

        if any(k in q for k in ["return", "refund", "billing", "open", "opened"]):
            recs.append(
                "Verify proof of purchase and policy rules: unopened items qualify within 14 days, while approved refunds take 5-7 business days via original payment method."
            )
        if any(k in q for k in ["warranty", "earbuds", "defect", "replace"]):
            recs.append(
                f"Prioritize QA audit on {top_def['product_name']} ({top_def['defect_rate_pct']}% defect rate) and confirm Audio 6-month vs other 12-month warranty terms."
            )
        if any(k in q for k in ["summary", "overall", "investigate", "recommend", "complaint"]):
            recs.append(
                f"Protect top revenue driver {top_prod['product_name']} and key market {top_city['city']} while auditing {top_def['product_name']} ({top_def['defect_rate_pct']}%)."
            )
        if not recs:
            recs.append(
                f"Monitor {top_def['product_name']} defect complaints ({top_def['defect_rate_pct']}%) and review cancelled/returned order reasons."
            )
        if rag_res.get("citations"):
            recs.append(f"Policy citations: {', '.join(rag_res['citations'])}.")
        return recs

    def manager_agent(self, query: str) -> dict:
        q = query.lower()

        need_analyst = any(
            k in q for k in ["revenue", "sales", "city", "product", "month", "online", "store", "summary", "performance", "investigate", "total"]
        )
        need_class = any(
            k in q for k in ["defect", "complaint", "review", "feedback", "category", "investigate", "recommend", "summary", "performance", "earbuds"]
        )
        need_rag = any(
            k in q for k in ["policy", "policies", "return", "refund", "warranty", "warranty period", "earbuds", "open", "opened", "delivery", "billing", "fulfillment", "recommend"]
        )

        analyst_out = self.data_analyst_agent() if need_analyst else {}
        class_out = self.classification_agent() if need_class else {}
        rag_out = self.knowledge_agent(query) if need_rag else {"answer": "Not required for this query.", "citations": []}
        recs = self.recommendation_agent(
            query=query,
            analyst=analyst_out or self.data_analyst_agent(),
            classification=class_out or self.classification_agent(),
            rag_res=rag_out,
        )

        return {
            "query": query,
            "data_analyst_agent": analyst_out,
            "classification_agent": class_out,
            "knowledge_agent": rag_out,
            "recommendation_agent": recs,
        }