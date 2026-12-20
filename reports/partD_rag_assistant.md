# Part D — RAG Customer Support Assistant

## Architecture

- Retrieval: TF-IDF vectorization with unigram and bigram features.
- Similarity: cosine similarity.
- Retrieval cutoff: Top 3.
- Query expansion: domain-specific vocabulary expansion to bridge differences between customer language and formal policy wording.
- Searchable document content: policy ID and policy text.
- Answer generation: extracts the highest-ranked policy text.
- Grounding: returns the policy document ID as the source.
- Abstention: returns a fallback response when the best retrieval score is below 0.05.

## Evaluation

Golden-set questions: 16

| Metric | Baseline | Improved |
|---|---:|---:|
| Top-1 accuracy | 0.5625 | 0.9375 |
| Recall@3 | 0.6250 | 1.0000 |
| MRR@3 | 0.5938 | 0.9688 |

All 16 expected policy documents were retrieved within the top 3 results.

15 of 16 questions retrieved the expected document at rank 1. One question retrieved it at rank 2.

## Manual Testing

Three customer queries were tested through the interactive CLI:

- Missing paneer roll: ZPOL-RF-01
- Delivery partner unreachable: ZPOL-DL-02
- Peanut allergy: ZPOL-QL-02

All three returned the expected policy text and source ID.

## Limitations

This is a retrieval-grounded extractive assistant, not a generative language model. It returns policy text directly rather than generating paraphrased responses.

Query expansion uses manually defined domain vocabulary. Unseen expressions may still produce weak retrieval results.

The golden set contains only 16 questions. These metrics are an initial evaluation, not proof of production readiness. Further testing with a larger and more diverse question set is required.
