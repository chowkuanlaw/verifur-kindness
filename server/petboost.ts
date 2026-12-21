// Long-wait boost for the demo pets. Generated from the real-data Kaggle notebook (demo_pet_boost.json):
// each fictional demo pet is described with PetFinder.my animal facts and scored by the long-stay model
// (trees on animal facts, ROC-AUC 0.733 on rescuers it never saw). A share of a pet likely to wait long pays
// more, a share of a pet likely to be adopted soon pays less, and the multipliers average 1 across the
// featured pets, so the sponsor's total budget does not change.
export const PET_BOOST: Record<string, number> = {
  comot: 0.815, tompok: 0.584, belang: 0.657, bobo: 1.243,
  kiki: 1.111, rambo: 1.198, mochi: 1.015, sushi: 1.377,
};

export const petBoost = (petId: string | null | undefined): number => (petId ? PET_BOOST[petId] ?? 1 : 1);
