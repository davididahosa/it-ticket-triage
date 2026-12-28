# IT Ticket Triage

Reads an IT support ticket and predicts its category (password, network,
hardware or software) and priority (high, medium or low).

## Run it

Windows (PowerShell):

```powershell
py -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python triage.py      # try your own tickets
.venv\Scripts\python evaluate.py    # measure accuracy
```

On Linux or macOS, use `python3 -m venv .venv` and `.venv/bin/python` instead.

## How it works

- **Category:** TF-IDF turns chunks of 3 to 5 letters into numbers and logistic
  regression picks the most likely category.
- **Priority:** simple phrase rules, so each decision can be explained.
- **Accuracy:** measured with 5-fold cross-validation.

## Results

| Version | Tickets | Accuracy on unseen tickets |
|---|---|---|
| First dataset | 120 | 68% |
| Expanded dataset | 230 | 85% |

Built with minimal AI assistance. I expanded the dataset and evaluated the results.

## Limitations

The training tickets are made-up examples, not real support data. The dataset is small, so accuracy on real tickets may differ.

## Roadmap

- [x] Classifier and priority rules
- [ ] Web form and SQLite database
- [ ] Dashboard with filters and ticket status
- [ ] Automated tests
