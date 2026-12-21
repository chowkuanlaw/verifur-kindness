// Long-wait boost for the demo pets. Each fictional demo pet is described with PetFinder.my animal facts and
// scored by the long-stay model from the real-data Kaggle notebook (demo_pet_boost.json: trees on animal facts,
// ROC-AUC 0.733 on rescuers it never saw). The model predicts, at listing time, the chance that a pet waits over
// 100 days. A pet that has ALREADY waited over 100 days is no longer a prediction: it is a long-stayer, so its
// risk is 1. A share of a pet likely to wait long pays more, a share of a pet likely to be adopted soon pays less,
// and the multipliers average 1 across the featured pets, so the sponsor's total budget does not change.
export const LONG_STAY_DAYS = 100;

/** Model risk at listing time (demo_pet_boost.json, real-data notebook) and days waited so far (demo data). */
export const PET_RISK: Record<string, { risk: number; waited_days?: number }> = {
  comot: { risk: 0.4559 }, tompok: { risk: 0.3265 }, belang: { risk: 0.3674, waited_days: 425 },
  bobo: { risk: 0.695 }, kiki: { risk: 0.621 }, rambo: { risk: 0.67 }, mochi: { risk: 0.5678 }, sushi: { risk: 0.7697 },
};

/** Risk used for pay: the model's risk, or 1 once the pet has already waited past the long-stay line. */
export const effectiveRisk = (p: { risk: number; waited_days?: number }) =>
  (p.waited_days ?? 0) > LONG_STAY_DAYS ? 1 : p.risk;

/** clip(risk / average risk of featured pets, 0.5, 2), rescaled to average 1 (same rule as the notebook). */
export function boostMultipliers(pets: Record<string, { risk: number; waited_days?: number }>): Record<string, number> {
  const ids = Object.keys(pets);
  const r = ids.map((id) => effectiveRisk(pets[id]));
  const mean = r.reduce((s, x) => s + x, 0) / r.length;
  const clipped = r.map((x) => Math.min(2, Math.max(0.5, x / mean)));
  const cm = clipped.reduce((s, x) => s + x, 0) / clipped.length;
  return Object.fromEntries(ids.map((id, i) => [id, Math.round((clipped[i] / cm) * 1000) / 1000]));
}

export const PET_BOOST: Record<string, number> = boostMultipliers(PET_RISK);

export const petBoost = (petId: string | null | undefined): number => (petId ? PET_BOOST[petId] ?? 1 : 1);

/** True when a pet's boost comes from the days it has already waited, not from the model's prediction. */
export const waitedLong = (petId: string): boolean => (PET_RISK[petId]?.waited_days ?? 0) > LONG_STAY_DAYS;
