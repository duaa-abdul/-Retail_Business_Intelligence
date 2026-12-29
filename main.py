import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import json
from src.task3_agents import MultiAgentSystem

SAMPLE_QUERIES = [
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

if __name__ == "__main__":
    system = MultiAgentSystem(data_dir="data", out_dir="outputs")
    print("Pipeline complete. Outputs: outputs/predictions.csv, outputs/dashboard.png, outputs/architecture.png")

    for q in SAMPLE_QUERIES:
        res = system.manager_agent(q)
        print("\n" + "=" * 65)
        print("QUERY:", q)
        print(json.dumps(res, indent=2, ensure_ascii=False))