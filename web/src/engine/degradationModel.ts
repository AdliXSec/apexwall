import type { CompoundDegradationModel, RacePayload, TireCompound } from '../types/race';

/**
 * Evaluasi kurva Fuel-Corrected Tire Degradation (identik dengan model Python di Colab):
 *   delta(age) = initial_offset + linear_slope * age + cliff_quad * max(0, age - cliff_age)^2
 */
export function predictTireDegradation(
  model: CompoundDegradationModel,
  tyreAge: number,
  wearMultiplier = 1.0
): number {
  const effectiveAge = Math.max(1, tyreAge) * wearMultiplier;
  const excess = Math.max(0, effectiveAge - model.cliff_age);
  return (
    model.initial_offset +
    model.linear_slope * effectiveAge +
    Math.min(8.5, model.cliff_quad * excess * excess)
  );
}

/**
 * Mengembalikan laju degradasi marginal pada umur ban tertentu (detik/lap tambahan).
 */
export function marginalDegradationRate(
  model: CompoundDegradationModel,
  tyreAge: number,
  wearMultiplier = 1.0
): number {
  const curr = predictTireDegradation(model, tyreAge, wearMultiplier);
  const prev = predictTireDegradation(model, Math.max(1, tyreAge - 1), wearMultiplier);
  return curr - prev;
}

/**
 * Menghasilkan titik kurva degradasi untuk grafik interaktif (Recharts),
 * mendukung SOFT, MEDIUM, HARD, dan INTERMEDIATE (untuk balapan hujan/mixed!).
 */
export function buildDegradationSeries(
  race: RacePayload,
  maxAge = 32,
  wearMultiplier = 1.0
): Array<{
  age: number;
  SOFT: number;
  MEDIUM: number;
  HARD: number;
  INTERMEDIATE?: number;
  SOFT_emp?: number;
  MEDIUM_emp?: number;
  HARD_emp?: number;
  INTERMEDIATE_emp?: number;
}> {
  const empMap: Record<TireCompound, Map<number, number>> = {
    SOFT: new Map(),
    MEDIUM: new Map(),
    HARD: new Map(),
    INTERMEDIATE: new Map(),
    WET: new Map(),
  };

  (['SOFT', 'MEDIUM', 'HARD', 'INTERMEDIATE'] as TireCompound[]).forEach((c) => {
    const m = race.degradation_models[c];
    if (!m) return;
    for (const pt of m.empirical_curve) {
      empMap[c].set(pt.age, pt.delta_mean);
    }
  });

  const interModel = race.degradation_models.INTERMEDIATE;
  const rows = [];
  for (let age = 1; age <= maxAge; age++) {
    rows.push({
      age,
      SOFT: Number(predictTireDegradation(race.degradation_models.SOFT, age, wearMultiplier).toFixed(3)),
      MEDIUM: Number(predictTireDegradation(race.degradation_models.MEDIUM, age, wearMultiplier).toFixed(3)),
      HARD: Number(predictTireDegradation(race.degradation_models.HARD, age, wearMultiplier).toFixed(3)),
      INTERMEDIATE: interModel
        ? Number(predictTireDegradation(interModel, age, wearMultiplier).toFixed(3))
        : undefined,
      SOFT_emp: empMap.SOFT.get(age),
      MEDIUM_emp: empMap.MEDIUM.get(age),
      HARD_emp: empMap.HARD.get(age),
      INTERMEDIATE_emp: empMap.INTERMEDIATE.get(age),
    });
  }
  return rows;
}
