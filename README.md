# VeriFur Kindness

**Verified kindness that funds rescue pets.** Companies and brands fund a challenge; people complete short kindness actions for rescue pets (share a pet, post a pet moment, a myth-buster quiz, a shelter visit); and only actions our models verify as genuine are paid, straight to shelters.

Entry for the [PetFinder.my – AI Fur Good](https://www.kaggle.com/competitions/petfinder-ai-fur-good) Kaggle hackathon, targeting the Community Engagement Award.

- Kaggle Notebook: _add link_
- Live demo: _add link_
- Demo video: _add link_

## What is here

| Path | What it does |
|---|---|
| `verifur/simulator.py` | Attack simulator: honest participants from [Malaysia-Personas-1m](https://huggingface.co/datasets/Chowkuan/Malaysia-Personas-1m), six documented cheating strategies, honest look-alikes |
| `verifur/features.py` | Rules-only verification (baseline) and 30 account-day fraud features, computed with no look-ahead |
| `verifur/model.py` | Model ladder, grouped cross-validation, extreme-signal layer, money metrics, JSON export and pure-Python scorer |
| `notebook/build_notebook.py` | Builds the self-contained Kaggle notebook from the package |
| `notebook/verifur_fraud_model.ipynb` | The Kaggle notebook |
| `docs/ATTACKS.md` | The attack recipes and their settings |

## Run

```bash
pip install -r requirements.txt
python notebook/build_notebook.py          # regenerate the notebook after changing verifur/
jupyter nbconvert --execute --to notebook notebook/verifur_fraud_model.ipynb
```

On Kaggle: upload the notebook, turn Internet on (it downloads the personas parquet), Run All. About 10 minutes on CPU. Outputs `verifur_fraud_model.json` (model, thresholds, honest signal limits) for the server.

## Validation approach

- Cross-validation grouped by cheating group, so a click farm, ring or bot operator is never in both training and test.
- Decisions per account-day, 48 hours after the day ends, using only information available by then.
- Money metrics: RM going to cheaters per RM1,000 paid, honest money delayed or rejected.
- **Unseen-attack test**: each strategy removed from training entirely, then tested.

All data is synthetic. Nothing is scraped from or sent to the live PetFinder.my site.

## License

MIT for code; CC BY 4.0 for written documentation.
