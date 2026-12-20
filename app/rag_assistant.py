import json
import re
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class ZomatoRAGAssistant:
    QUERY_EXPANSIONS = {
        "never received": "missing wrong items not delivered",
        "paneer roll": "food item missing",
        "compensated": "refund compensation",
        "money comes back": "refund payment returned",
        "cancelled order": "order cancellation refund",
        "started cooking": "preparation started food prepared",
        "delivery partner": "rider delivery person",
        "not picking up calls": "cannot be reached unreachable phone",
        "UPI debited": "money debited payment deducted",
        "no order": "order not placed",
        "reversed": "automatic refund payment reversal",
        "pay cash": "cash on delivery COD",
        "party order": "large order",
        "personal data erased": "account deletion delete personal information",
        "mobile number": "registered phone number",
        "profile": "account",
        "spoiled": "food quality complaint bad food",
        "dal": "food item",
        "allergic": "allergy allergen",
        "peanuts": "allergy",
        "kitchen": "restaurant",
        "coupon codes": "promo codes discount codes",
        "both applied": "stacking multiple codes",
        "weekday": "Tuesday payout payment",
        "Gold members": "Gold membership free delivery",
        "delivery fee": "free delivery charges",
        "rupee order": "INR order value",
    }

    def __init__(self, knowledge_path="data/help_center.json"):
        with open(knowledge_path, encoding="utf-8") as file:
            self.documents = json.load(file)

        self.document_texts = [
            f'{doc["doc_id"]} {doc["text"]}'
            for doc in self.documents
        ]

        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),
            sublinear_tf=True,
        )

        self.document_matrix = self.vectorizer.fit_transform(
            self.document_texts
        )

    def expand_query(self, question):
        expanded = question.lower()

        for phrase, replacement in self.QUERY_EXPANSIONS.items():
            if phrase.lower() in expanded:
                expanded += " " + replacement

        return expanded

    def retrieve(self, question, top_k=3):
        query = self.expand_query(question)

        query_vector = self.vectorizer.transform([query])

        similarities = cosine_similarity(
            query_vector,
            self.document_matrix,
        ).flatten()

        ranked_indices = sorted(
            range(len(similarities)),
            key=lambda index: similarities[index],
            reverse=True,
        )

        results = []

        for index in ranked_indices:
            score = float(similarities[index])

            if score <= 0:
                continue

            results.append({
                "doc_id": self.documents[index]["doc_id"],
                "text": self.documents[index]["text"],
                "score": score,
            })

            if len(results) >= top_k:
                break

        return results

    def answer(self, question, top_k=3, min_score=0.05):
        results = self.retrieve(question, top_k=top_k)

        if not results or results[0]["score"] < min_score:
            return {
                "answer": (
                    "I couldn't find a sufficiently relevant policy. "
                    "Please contact Zomato customer support for assistance."
                ),
                "sources": [],
                "confidence": results[0]["score"] if results else 0.0,
            }

        best = results[0]

        return {
            "answer": best["text"],
            "sources": [{
                "doc_id": best["doc_id"],
                "text": best["text"],
            }],
            "confidence": best["score"],
        }


if __name__ == "__main__":
    assistant = ZomatoRAGAssistant()

    print("Zomato Support Assistant")
    print("Type 'exit' to quit.\n")

    while True:
        question = input("You: ").strip()

        if question.lower() in {"exit", "quit"}:
            break

        if not question:
            continue

        result = assistant.answer(question)

        print("\nAssistant:", result["answer"])

        if result["sources"]:
            print("Source:", result["sources"][0]["doc_id"])

        print("Retrieval score:", round(result["confidence"], 4))
        print()
