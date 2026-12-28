"""Measure how well the model does on tickets it was not trained on."""

from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from triage import build_model, load_tickets

texts, categories = load_tickets()

# Split the data into 5 parts. Train on 4, test on the 5th, and repeat so that
# every ticket is tested exactly once by a model that never saw it.
folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
predictions = cross_val_predict(build_model(), texts, categories, cv=folds)

print(f"Tickets: {len(texts)}")
print(f"Accuracy on unseen tickets: {accuracy_score(categories, predictions):.0%}\n")
print(classification_report(categories, predictions))

print("Mistakes:")
for text, actual, predicted in zip(texts, categories, predictions):
    if actual != predicted:
        print(f"  {text}  [actual: {actual}, predicted: {predicted}]")
