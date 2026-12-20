from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity


RANDOM_STATE = 42
TOP_K = 5
MIN_LIKE_RATING = 4

interactions = pd.read_csv("data/interactions.csv")
restaurants = pd.read_csv("data/restaurants.csv")

interactions = (
    interactions.groupby(["user_id", "restaurant_id"], as_index=False)["rating"]
    .mean()
)

rng = np.random.RandomState(RANDOM_STATE)
test_indices = []

for _, group in interactions.groupby("user_id"):
    if len(group) >= 2:
        test_indices.append(rng.choice(group.index))

test = interactions.loc[test_indices].copy()
train = interactions.drop(index=test_indices).copy()

user_item = train.pivot(
    index="user_id",
    columns="restaurant_id",
    values="rating",
).fillna(0)

item_similarity = cosine_similarity(user_item.T)
item_ids = user_item.columns.to_numpy()
item_to_index = {item: i for i, item in enumerate(item_ids)}

popular_scores = (
    train.assign(liked=(train["rating"] >= MIN_LIKE_RATING).astype(int))
    .groupby("restaurant_id")["liked"]
    .sum()
    .reindex(item_ids, fill_value=0)
    .to_numpy()
)

def recommend(user_id, top_k=TOP_K):
    if user_id not in user_item.index:
        scores = popular_scores.astype(float)
        seen = set()
    else:
        ratings = user_item.loc[user_id].to_numpy()
        seen = set(user_item.columns[ratings > 0])

        liked_indices = np.where(ratings >= MIN_LIKE_RATING)[0]

        if len(liked_indices):
            weights = ratings[liked_indices] - (MIN_LIKE_RATING - 1)
            scores = item_similarity[:, liked_indices] @ weights
        else:
            scores = popular_scores.astype(float)

    ranked = np.argsort(-scores)

    recommendations = [
        item_ids[i]
        for i in ranked
        if item_ids[i] not in seen
    ][:top_k]

    return recommendations


# Evaluate only held-out interactions rated 4 or 5.
relevant_test = test[test["rating"] >= MIN_LIKE_RATING]

hits = 0
reciprocal_ranks = []
evaluated_users = 0

for row in relevant_test.itertuples(index=False):
    recs = recommend(row.user_id)
    evaluated_users += 1

    if row.restaurant_id in recs:
        hits += 1
        reciprocal_ranks.append(1 / (recs.index(row.restaurant_id) + 1))
    else:
        reciprocal_ranks.append(0)

hit_rate = hits / evaluated_users if evaluated_users else 0
mrr = np.mean(reciprocal_ranks) if reciprocal_ranks else 0

# Generate example recommendations for up to 20 users.
sample_users = user_item.index[:20]
recommendation_rows = []

for user_id in sample_users:
    for rank, restaurant_id in enumerate(recommend(user_id), start=1):
        recommendation_rows.append({
            "user_id": user_id,
            "rank": rank,
            "restaurant_id": restaurant_id,
        })

recommendation_df = pd.DataFrame(recommendation_rows)

if not recommendation_df.empty:
    recommendation_df = recommendation_df.merge(
        restaurants,
        on="restaurant_id",
        how="left",
    )

Path("outputs").mkdir(exist_ok=True)
Path("reports").mkdir(exist_ok=True)

recommendation_df.to_csv(
    "outputs/restaurant_recommendations.csv",
    index=False,
)

report = f"""# Part C — Restaurant Recommender

## Method
Item-based collaborative filtering using cosine similarity between
restaurant rating vectors.

- Random seed: {RANDOM_STATE}
- Minimum rating treated as relevant: {MIN_LIKE_RATING}
- Recommendation cutoff: Top {TOP_K}
- Duplicate user-restaurant ratings aggregated using mean.
- One interaction held out per user with at least two interactions.

## Dataset and split
- Total interactions: {len(interactions)}
- Training interactions: {len(train)}
- Held-out interactions: {len(test)}
- Held-out relevant interactions (rating >= 4): {evaluated_users}

## Evaluation
- Hit Rate@{TOP_K}: {hit_rate:.4f}
- MRR@{TOP_K}: {mrr:.4f}
- Relevant held-out items recommended: {hits}

## Limitations
This is an offline rating-based recommender. The interaction user_id is
not joined to customers.customer_id. Users with no positive training
ratings receive a popularity-based fallback. Evaluation uses one
held-out interaction per eligible user and does not establish real-world
business impact.
"""

Path("reports/partC_restaurant_recommender.md").write_text(report)

print("\nRESTAURANT RECOMMENDER")
print("Total interactions:", len(interactions))
print("Training interactions:", len(train))
print("Held-out interactions:", len(test))
print("Relevant held-out interactions:", evaluated_users)
print(f"Hit Rate@{TOP_K}: {hit_rate:.4f}")
print(f"MRR@{TOP_K}: {mrr:.4f}")
print("Relevant items recommended:", hits)
print("\nExample recommendations:")
print(recommendation_df.head(10).to_string(index=False))
print("\nSaved: outputs/restaurant_recommendations.csv")
print("Saved: reports/partC_restaurant_recommender.md")
