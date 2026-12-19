// Headline figures from the Kaggle notebook's locked holdout (section 8 of verifur-kindness, version 5):
// a quarter of people and cheating groups set aside before training, lines drawn on training data only.
// Copied from verifur_headline.json ("holdout"); update together with the notebook.
export const HOLDOUT = {
  source: "Kaggle notebook, locked holdout (version 5)",
  rules_only: { "RM to cheats per RM1,000 paid": 32.31 },
  final: {
    "RM to cheats per RM1,000 paid": 0.2,
    "Honest money delayed for review (%)": 2.8,
    "Honest money rejected (%)": 0.56,
    "Honest people with a rejected day (%)": 2.92,
  },
} as const;
