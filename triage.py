"""Predict the category and priority of an IT support ticket."""

import csv
import re
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

DATA_FILE = Path(__file__).parent / "tickets.csv"

# Priority uses rules, not machine learning, so every decision can be explained.
HIGH_PHRASES = ["everyone", "whole", "all users", "urgent", "virus", "hacked",
                "someone else knows", "exam"]
LOW_PHRASES = ["how do i", "i need a second", "please install", "when possible"]


def load_tickets(path=DATA_FILE):
    """Return two lists: the ticket texts and their categories."""
    with open(path, newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    return [row["text"] for row in rows], [row["category"] for row in rows]


def build_model():
    """TF-IDF turns text into numbers; logistic regression picks a category.

    It uses chunks of 3 to 5 letters instead of whole words, so related words
    such as "print", "printer" and "printing" look similar to the model.
    """
    return make_pipeline(
        TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True),
        LogisticRegression(max_iter=1000),
    )


def contains_phrase(text, phrases):
    """True if any phrase appears as whole words, so 'exam' ignores 'example'."""
    return any(re.search(rf"\b{re.escape(p)}\b", text.lower()) for p in phrases)


def predict_priority(text):
    if contains_phrase(text, HIGH_PHRASES):
        return "high"
    if contains_phrase(text, LOW_PHRASES):
        return "low"
    return "medium"


def triage(model, text):
    """Return the category, the model's confidence (0 to 1) and the priority."""
    probabilities = model.predict_proba([text])[0]
    best = probabilities.argmax()
    return {
        "category": str(model.classes_[best]),
        "confidence": float(probabilities[best]),
        "priority": predict_priority(text),
    }


def main():
    texts, categories = load_tickets()
    model = build_model().fit(texts, categories)
    print("Describe an IT problem (or press Enter to quit).")
    while text := input("\nTicket: ").strip():
        result = triage(model, text)
        print(f"  Category:   {result['category']} ({result['confidence']:.0%} confident)")
        print(f"  Priority:   {result['priority']}")


if __name__ == "__main__":
    main()
