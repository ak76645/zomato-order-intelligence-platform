# Part C — Restaurant Recommender

## Method
Item-based collaborative filtering using cosine similarity between
restaurant rating vectors.

- Random seed: 42
- Minimum rating treated as relevant: 4
- Recommendation cutoff: Top 5
- Duplicate user-restaurant ratings aggregated using mean.
- One interaction held out per user with at least two interactions.

## Dataset and split
- Total interactions: 19694
- Training interactions: 16718
- Held-out interactions: 2976
- Held-out relevant interactions (rating >= 4): 947

## Evaluation
- Hit Rate@5: 0.1489
- MRR@5: 0.0719
- Relevant held-out items recommended: 141

## Limitations
This is an offline rating-based recommender. The interaction user_id is
not joined to customers.customer_id. Users with no positive training
ratings receive a popularity-based fallback. Evaluation uses one
held-out interaction per eligible user and does not establish real-world
business impact.
