# VeriFur Kindness

**Verified kindness that funds rescue pets.** Companies and brands fund a challenge; people complete short kindness actions for rescue pets (share a pet, post a pet moment, a myth-buster quiz, a shelter visit); and only actions our models verify as genuine are paid, straight to shelters.

Entry for the [PetFinder.my – AI Fur Good](https://www.kaggle.com/competitions/petfinder-ai-fur-good) Kaggle hackathon, targeting the Community Engagement Award.

- Kaggle notebooks: [fraud model](https://www.kaggle.com/code/chowkuanlaw/verifur-kindness) · [cat-or-dog photo check](https://www.kaggle.com/code/chowkuanlaw/verifur-petcheck)
- Live demo: https://verifur-kindness.vercel.app (public reviewer key for judges: `demo-admin`. It opens the review queue and can settle or approve the simulated money, but it cannot wipe the demo; that needs a private owner key)
- Demo video: https://youtu.be/to-iSZpJtNQ

## The app

A mobile-first web app (Vite + TypeScript) with one serverless API function on Vercel and a Postgres database.

- **Join** with an email code, then do kindness actions: share a rescue pet (paid when 2 different people open the link within 48 hours), post a pet moment (cat-or-dog check, duplicate-photo hash and photo time run on the phone), a 5-question myth quiz, or a shelter visit (daily QR code + location).
- **Settlement**: 48 hours after each day ends, the server runs the same rules, 34 features, boosted-trees model and extreme-signal check as the notebook, then pays, holds or rejects the day. Paid money is split across the shelters the actions supported and written to a ledger.
- **Fair by design**: every held or rejected day shows plain-language reasons and can be appealed; a reviewer queue decides grey cases.
- **Sponsor dashboard**: money released, stopped and in review, verified actions, shelters funded, daily chart, and a check on the simulated history.

The TypeScript engine (`server/engine/`) is tested against the Python engine (`tests/parity.test.ts`): identical rule decisions on 3,824 actions, and identical features, scores and extreme signals on 1,302 account-days.

### Run locally

```bash
npm install
npm run seed      # fictional challenge, shelters, pets + 3 weeks of simulated history
npm run dev       # http://localhost:5173 (reviewer key: demo-admin)
npm test          # parity test + end-to-end API test
```

### Deploy (Vercel + Neon)

1. Import the repo in Vercel (framework: Vite).
2. Add a Neon Postgres database from the Vercel Marketplace (sets `DATABASE_URL`).
3. Set `SESSION_SECRET`, `ADMIN_KEY` and `CRON_SECRET` (see `.env.example`). Optionally set `OWNER_KEY` to allow wiping and reloading the demo; without it, wiping is off.
4. Seed once from your machine: `DATABASE_URL=... npm run seed`.
5. The nightly cron (`vercel.json`) settles due days at 00:10 Malaysia time.

To install a new model from Kaggle: `node scripts/import-model.mjs path/to/verifur_fraud_model.json`, then rerun `npm test`.

### Simulated hooks and honest limits

| Part | Status |
|---|---|
| Sponsor money and shelter payouts | **Simulated**: ledger only, no real payment rails |
| Sign-in email | Simulated in demo mode (code shown on screen); real email via Resend when configured |
| Shelter visits | Real QR + location check; demo mode can simulate a visit (labelled in the data) |
| Hosting/VPN network detection | Short list of cloud IP ranges; production would use an IP-to-ASN database |
| Cat-or-dog check | Installed (v3): MobileNetV3-Small, runs in the browser. A photo passes only if both a pet / not-pet head trained on Kaggle and ImageNet's own cat-and-dog score agree. On held-out data 98.9% of pet photos pass and 1.5% of non-pet images of kinds never seen in training pass (the trained head alone: 1.6%; ImageNet's score alone: 54%). A blank/noise guard runs first |
| Trust boundary | The pet check and photo hash run on the phone, so a modified app could fake them; the fraud model still sees the account's behaviour. A production version would re-check photos on the server |
| Scale | Settlement loads one challenge's activity into memory: fine for tens of thousands of actions |

## What is here

| Path | What it does |
|---|---|
| `verifur/simulator.py` | Attack simulator: honest participants from [Malaysia-Personas-1m](https://huggingface.co/datasets/Chowkuan/Malaysia-Personas-1m), six documented cheating strategies, honest look-alikes |
| `verifur/features.py` | Rules-only verification (baseline) and 34 account-day fraud features (including 4 ring features), computed with no look-ahead |
| `verifur/model.py` | Model ladder, grouped cross-validation, extreme-signal layer, money metrics, JSON export and pure-Python scorer |
| `notebook/build_notebook.py` | Builds the self-contained Kaggle notebook from the package |
| `notebook/verifur_fraud_model.ipynb` | The Kaggle notebook |
| `notebook/build_petcheck_notebook.py`, `notebook/verifur_petcheck.ipynb` | The cat-or-dog photo check notebook (MobileNetV3-Small, exported to ONNX) |
| `docs/ATTACKS.md` | The attack recipes and their settings |
| `server/engine/` | TypeScript port of the rules, features and model scorer used live |
| `server/api.ts`, `server/settle.ts` | API routes, share-link tracking, settlement, ledger, appeals, dashboards |
| `src/` | The web app |
| `scripts/seed.ts` | Demo data and simulated history |
| `tests/` | Python-vs-TypeScript parity test and end-to-end API test |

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
