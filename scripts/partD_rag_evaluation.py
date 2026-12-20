import json
from pathlib import Path

import numpy as np

from app.rag_assistant import ZomatoRAGAssistant


TOP_K = 3

assistant = ZomatoRAGAssistant()

with open("data/golden_set.json", encoding="utf-8") as file:
    golden_set = json.load(file)

results = []
hits = []
reciprocal_ranks = []
top1_correct = []

for item in golden_set:
    question = item["question"]
    expected = item["expected_doc_id"]

    retrieved = assistant.retrieve(question, top_k=TOP_K)
    retrieved_ids = [doc["doc_id"] for doc in retrieved]

    rank = (
        retrieved_ids.index(expected) + 1
        if expected in retrieved_ids
        else None
    )

    hits.append(int(rank is not None))
    reciprocal_ranks.append(1 / rank if rank else 0)
    top1_correct.append(int(bool(retrieved_ids) and retrieved_ids[0] == expected))

    results.append({
        "question": question,
        "expected_doc_id": expected,
        "retrieved_doc_ids": retrieved_ids,
        "correct_rank": rank,
        "top1_correct": bool(top1_correct[-1]),
    })

recall_at_3 = float(np.mean(hits))
mrr_at_3 = float(np.mean(reciprocal_ranks))
top1_accuracy = float(np.mean(top1_correct))

Path("reports").mkdir(exist_ok=True)
Path("outputs").mkdir(exist_ok=True)

with open("outputs/rag_evaluation_results.json", "w", encoding="utf-8") as file:
    json.dump(results, file, indent=2)

report = f"""# Part D — RAG Customer Support Assistant

## Architecture
- Retrieval: TF-IDF vectorization with unigram and bigram features.
- Similarity: cosine similarity.
- Retrieval cutoff: Top {TOP_K}.
- Answer generation: extracts the highest-ranked policy text.
- Grounding: returns the policy document ID as the source.
- Abstention: returns a fallback response when the best retrieval
  score is below 0.05.

## Evaluation

Golden-set questions: {len(golden_set)}

- Top-1 accuracy: {top1_accuracy:.4f}
- Recall@{TOP_K}: {recall_at_3:.4f}
- MRR@{TOP_K}: {mrr_at_3:.4f}

## Limitations
This is a retrieval-grounded extractive assistant, not a generative
language model. It returns policy text directly rather than generating
paraphrased responses. TF-IDF may miss semantic matches when users
describe policies using substantially different wording.

The golden set contains only {len(golden_set)} questions, so these
metrics are an initial evaluation rather than proof of production
readiness.
"""

Path("reports/partD_rag_assistant.md").write_text(report)

print("\nRAG CUSTOMER SUPPORT EVALUATION")
print("Golden-set questions:", len(golden_set))
print(f"Top-1 accuracy: {top1_accuracy:.4f}")
print(f"Recall@{TOP_K}: {recall_at_3:.4f}")
print(f"MRR@{TOP_K}: {mrr_at_3:.4f}")

print("\nQuestion-level results:")
for result in results:
    print(
        f"Expected: {result['expected_doc_id']} | "
        f"Retrieved: {result['retrieved_doc_ids']} | "
        f"Rank: {result['correct_rank']}"
    )

print("\nSaved: outputs/rag_evaluation_results.json")
print("Saved: reports/partD_rag_assistant.md")
