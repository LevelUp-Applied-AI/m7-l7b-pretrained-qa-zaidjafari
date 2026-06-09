import os
import re
import string
import json
import pandas as pd
from transformers import pipeline

def get_data_path():
    """Returns the data path from environment or default."""
    return os.getenv("DATA_PATH", "data/tech_news_qa.csv")

def get_qa_model_name():
    """Returns the hardcoded QA model name."""
    return "distilbert-base-cased-distilled-squad"

def load_examples(data_path: str) -> pd.DataFrame:
    """Loads CSV and checks schema."""
    df = pd.read_csv(data_path)
    required = ["qid", "question", "context", "gold_answer"]
    for col in required:
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}")
    return df

# ==========================================
# Task 1: Normalization and Metric Functions
# ==========================================

def normalize_answer(s: str) -> str:
    """Apply SQuAD-style normalization."""
    s = s.lower()
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = "".join(ch for ch in s if ch not in string.punctuation)
    s = " ".join(s.split())
    return s

def exact_match(pred: str, gold: str) -> int:
    """Return 1 if normalized prediction equals normalized gold, else 0."""
    return 1 if normalize_answer(pred) == normalize_answer(gold) else 0

def token_f1(pred: str, gold: str) -> float:
    """Compute token-F1 between prediction and gold after normalization."""
    pred_norm = normalize_answer(pred)
    gold_norm = normalize_answer(gold)
    
    if not pred_norm and not gold_norm:
        return 1.0
    if not pred_norm or not gold_norm:
        return 0.0
        
    pred_tokens = pred_norm.split()
    gold_tokens = gold_norm.split()
    
    pred_counter = {}
    for t in pred_tokens:
        pred_counter[t] = pred_counter.get(t, 0) + 1
        
    gold_counter = {}
    for t in gold_tokens:
        gold_counter[t] = gold_counter.get(t, 0) + 1
        
    overlap = 0
    for token in pred_counter:
        if token in gold_counter:
            overlap += min(pred_counter[token], gold_counter[token])
            
    if overlap == 0:
        return 0.0
        
    precision = overlap / len(pred_tokens)
    recall = overlap / len(gold_tokens)
    
    f1 = 2 * (precision * recall) / (precision + recall)
    return float(f1)

# ==========================================
# Task 2 & 3: Build Pipeline and Predict One
# ==========================================

def build_qa_pipeline(model_name: str):
    """Construct a Hugging Face question-answering pipeline."""
    return pipeline("question-answering", model=model_name)

def predict_one(qa, question: str, context: str) -> str:
    """Run the QA pipeline on one pair and return answer string only."""
    res = qa(question=question, context=context)
    return res["answer"]

# ==========================================
# Task 4: Evaluate Over the Dataset
# ==========================================

def evaluate_qa(qa, examples: pd.DataFrame) -> dict:
    """Evaluate the QA pipeline over a DataFrame of examples."""
    predictions_list = []
    total_em = 0
    total_f1 = 0
    n = len(examples)
    
    print(f"Running evaluation over {n} examples...")
    for idx, row in examples.iterrows():
        qid = str(row["qid"])
        question = str(row["question"])
        context = str(row["context"])
        gold = str(row["gold_answer"])
        
        # Get prediction
        pred = predict_one(qa, question, context)
        
        # Calculate metrics
        em_score = exact_match(pred, gold)
        f1_score = token_f1(pred, gold)
        
        total_em += em_score
        total_f1 += f1_score
        
        # Context excerpt must be first 80 chars
        excerpt = context[:80]
        
        predictions_list.append({
            "qid": qid,
            "question": question,
            "context_excerpt": excerpt,
            "gold_answer": gold,
            "predicted_answer": pred,
            "em": int(em_score),
            "f1": float(f1_score)
        })
        
    return {
        "em": float(total_em / n) if n > 0 else 0.0,
        "f1": float(total_f1 / n) if n > 0 else 0.0,
        "n": int(n),
        "predictions": predictions_list
    }

def main():
    """Main orchestration function."""
    data_path = get_data_path()
    model_name = get_qa_model_name()
    
    print(f"Loading data from {data_path}...")
    examples = load_examples(data_path)
    
    print(f"Loading QA pipeline for model: {model_name}...")
    qa = build_qa_pipeline(model_name)
    
    # Run evaluation
    results = evaluate_qa(qa, examples)
    
    # Unpack results
    metrics = {
        "em": round(results["em"], 4),
        "f1": round(results["f1"], 4),
        "n": results["n"],
        "model": model_name
    }
    
    # Save qa_metrics.json
    with open("qa_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print("Saved qa_metrics.json")
    
    # Save qa_predictions.csv
    pred_df = pd.DataFrame(results["predictions"])
    pred_df.to_csv("qa_predictions.csv", index=False)
    print("Saved qa_predictions.csv")

if __name__ == "__main__":
    main()