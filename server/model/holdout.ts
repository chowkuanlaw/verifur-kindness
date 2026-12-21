// Headline figures from the Kaggle notebook's locked holdout (section 8 of verifur-kindness, version 7):
// a quarter of every cheating strategy's groups and of honest people set aside before training,
// lines drawn on training data only. Copied from verifur_headline.json ("holdout"); update together with the notebook.
export const HOLDOUT = {
  source: "Kaggle notebook, locked holdout (version 7)",
  rules_only: { "RM to cheats per RM1,000 paid": 219.9 },
  final: {
    "RM to cheats per RM1,000 paid": 0.11,
    "Honest money delayed for review (%)": 3.73,
    "Honest money rejected (%)": 1.11,
    "Honest people with a rejected day (%)": 5.99,
  },
} as const;
