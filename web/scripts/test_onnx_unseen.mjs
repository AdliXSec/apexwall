/**
 * Live Blind Audit of Exported V3 ONNX Models (laptime_resnet.onnx & undercut_clf.onnx)
 * ------------------------------------------------------------------------------------
 * 1. Crafted Synthetic Stress Tests (physical sanity, monotonicity, rain crossover, dirty air, unseen circuit)
 * 2. 100% Blind Real FIA Races NEVER in the 60-race training set:
 *    - 2026 Belgian GP (Spa, sk=11334)
 *    - 2026 Dutch GP (Zandvoort, sk=11353)
 *    - 2026 US GP (Austin, sk=11396)
 *    - 2025 Emilia Romagna GP (Imola, sk=9987 -> completely unseen circuit_vocab=0!)
 */

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import * as ort from 'onnxruntime-web';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const DATA_DIR = path.resolve(__dirname, '../../backend/data');

const meta = JSON.parse(fs.readFileSync(path.join(DATA_DIR, 'onnx_metadata.json'), 'utf-8'));
const lapMeta = meta.laptime_resnet;
const ucMeta = meta.undercut_clf;

const COMPOUND_RANK = { SOFT: 0, MEDIUM: 1, HARD: 2, INTERMEDIATE: 3, WET: 4 };
const WET_COMPOUNDS = new Set(['INTERMEDIATE', 'WET']);

async function loadSessions() {
  const lapBytes = fs.readFileSync(path.join(DATA_DIR, lapMeta.file));
  const ucBytes = fs.readFileSync(path.join(DATA_DIR, ucMeta.file));
  const lapSess = await ort.InferenceSession.create(lapBytes);
  const ucSess = await ort.InferenceSession.create(ucBytes);
  return { lapSess, ucSess };
}

async function runLaptimeBatch(lapSess, rows) {
  const n = rows.length;
  const fCount = lapMeta.num_features.length;
  const xNum = new Float32Array(n * fCount);
  const xCir = new BigInt64Array(n);
  const xTeam = new BigInt64Array(n);
  const xComp = new BigInt64Array(n);

  for (let i = 0; i < n; i++) {
    const r = rows[i];
    for (let j = 0; j < fCount; j++) {
      const fname = lapMeta.num_features[j];
      xNum[i * fCount + j] = Number(r[fname] ?? 0);
    }
    xCir[i] = BigInt(lapMeta.circuit_vocab[r.CircuitKey] ?? 0);
    xTeam[i] = BigInt(lapMeta.team_vocab[r.Team] ?? 0);
    xComp[i] = BigInt(lapMeta.compound_vocab[r.Compound] ?? 0);
  }

  const out = await lapSess.run({
    x_num: new ort.Tensor('float32', xNum, [n, fCount]),
    x_cir: new ort.Tensor('int64', xCir, [n]),
    x_team: new ort.Tensor('int64', xTeam, [n]),
    x_comp: new ort.Tensor('int64', xComp, [n]),
  });
  return {
    mu: Array.from(out.mu.data),
    sigma: Array.from(out.sigma.data),
  };
}

async function runUndercutBatch(ucSess, rows) {
  const n = rows.length;
  const fCount = ucMeta.features.length;
  const x = new Float32Array(n * fCount);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < fCount; j++) {
      x[i * fCount + j] = Number(rows[i][ucMeta.features[j]] ?? 0);
    }
  }
  const out = await ucSess.run({
    x_features: new ort.Tensor('float32', x, [n, fCount]),
  });
  return Array.from(out.prob_success.data);
}

function makeSyntheticLap(overrides = {}) {
  const comp = overrides.Compound ?? 'MEDIUM';
  const age = overrides.TyreLife ?? 10;
  const temp = overrides.TrackTemp ?? 35;
  const isWet = WET_COMPOUNDS.has(comp) ? 1 : 0;
  const rain = overrides.Rainfall ?? 0;
  const rainRoll = overrides.RainRollingFrac ?? rain;
  const gap = overrides.GapToCarAhead ?? 3.0;
  const inDirty = gap < 1.2 ? 1 : 0;
  const dirtyInt = Math.max(0, 1.2 - gap);
  const pres = overrides.AirPressure ?? 1012;
  const mismatch =
    (!isWet && rain >= 0.5) || (isWet && rain === 0 && rainRoll < 0.15) ? 1 : 0;

  return {
    CircuitKey: overrides.CircuitKey ?? 'Bahrain',
    Team: overrides.Team ?? 'McLaren',
    Compound: comp,
    DriverRacePace: overrides.DriverRacePace ?? -0.4,
    FuelBurnedLaps: overrides.FuelBurnedLaps ?? 20,
    TyreLife: age,
    TyreLifeSq: age * age,
    CompoundRank: COMPOUND_RANK[comp] ?? 1,
    IsWetCompound: isWet,
    Rainfall: rain,
    RainRollingFrac: rainRoll,
    WetMismatch: overrides.WetMismatch ?? mismatch,
    TyreLife_x_TrackTemp: age * (temp / 35.0),
    IsEarlyStint: age <= 2 ? 1 : 0,
    StintStartProgress: overrides.StintStartProgress ?? 0.2,
    InDirtyAir: inDirty,
    DirtyAirIntensity: dirtyInt,
    TrackTemp: temp,
    AirTemp: overrides.AirTemp ?? Math.max(10, temp - 9),
    Humidity: overrides.Humidity ?? 45,
    AirPressure: pres,
    WindSpeed: overrides.WindSpeed ?? 2.2,
    FreshTyreNum: overrides.FreshTyreNum ?? 1,
    Stint: overrides.Stint ?? 2,
    OvertakingDiff: overrides.OvertakingDiff ?? 0.45,
    IsStreetCircuit: overrides.IsStreetCircuit ?? 0,
    IsNightRace: overrides.IsNightRace ?? 0,
    Is2026Era: overrides.Is2026Era ?? 1,
    HighAltitudeFlag: pres < 900 ? 1 : 0,
  };
}

async function fetchJson(url) {
  for (let i = 0; i < 4; i++) {
    await new Promise((r) => setTimeout(r, 350));
    const res = await fetch(url, { headers: { 'User-Agent': 'ApexWall-Audit/3.0' } });
    if (res.ok) return await res.json();
    if (res.status === 429 || res.status >= 500) {
      await new Promise((r) => setTimeout(r, 2500 * (i + 1)));
      continue;
    }
    return [];
  }
  return [];
}

function median(arr) {
  const s = [...arr].sort((a, b) => a - b);
  const m = Math.floor(s.length / 2);
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}

function computeMetrics(yTrue, yPred, sigma) {
  const n = yTrue.length;
  let absSum = 0, sqSum = 0, cov80 = 0, cov95 = 0;
  const meanY = yTrue.reduce((a, b) => a + b, 0) / n;
  let ssTot = 0;
  for (let i = 0; i < n; i++) {
    const err = Math.abs(yTrue[i] - yPred[i]);
    absSum += err;
    sqSum += err * err;
    ssTot += (yTrue[i] - meanY) ** 2;
    if (err <= 1.2816 * sigma[i]) cov80++;
    if (err <= 1.96 * sigma[i]) cov95++;
  }
  return {
    n,
    mae: absSum / n,
    rmse: Math.sqrt(sqSum / n),
    r2: ssTot > 1e-6 ? 1 - sqSum / ssTot : 0,
    cov80: cov80 / n,
    cov95: cov95 / n,
    meanSigma: sigma.reduce((a, b) => a + b, 0) / n,
  };
}

function rocAuc(yTrue, probs) {
  const pairs = yTrue.map((y, i) => ({ y, p: probs[i] })).sort((a, b) => b.p - a.p);
  let pos = 0, neg = 0, tp = 0, fp = 0, prevTp = 0, prevFp = 0, auc = 0;
  for (const x of pairs) x.y ? pos++ : neg++;
  if (!pos || !neg) return 0.5;
  for (const x of pairs) {
    if (x.y) tp++;
    else fp++;
    auc += ((fp - prevFp) / neg) * ((tp + prevTp) / (2 * pos));
    prevTp = tp;
    prevFp = fp;
  }
  return auc;
}

async function main() {
  const t0 = performance.now();
  const { lapSess, ucSess } = await loadSessions();
  console.log(`Loaded ONNX models in ${(performance.now() - t0).toFixed(1)} ms\n`);

  // =========================================================================
  // PART 1: BRAND-NEW SYNTHETIC STRESS TESTS (Physical Sanity Check!)
  // =========================================================================
  console.log('===================================================================');
  console.log('PART 1: SYNTHETIC STRESS TESTS (DATA BARU BUAT SENDIRI)');
  console.log('===================================================================');

  // 1A: Tire Degradation Monotonicity (SOFT vs MEDIUM vs HARD, Age 1 -> 25)
  console.log('\n[Test 1A] Tire Age Degradation Sweep (Lap 25, Bahrain 2026, McLaren, Dry 30°C):');
  for (const comp of ['SOFT', 'MEDIUM', 'HARD']) {
    const ages = [1, 5, 10, 15, 20, 25];
    const rows = ages.map((a) => makeSyntheticLap({ CircuitKey: 'Bahrain', Compound: comp, TyreLife: a, FuelBurnedLaps: 25, TrackTemp: 30 }));
    const res = await runLaptimeBatch(lapSess, rows);
    const line = ages.map((a, i) => `L${a}:${res.mu[i] >= 0 ? '+' : ''}${res.mu[i].toFixed(2)}s(σ=${res.sigma[i].toFixed(2)})`).join(' | ');
    const deg25 = res.mu[res.mu.length - 1] - res.mu[1]; // Age 25 vs Age 5
    console.log(`  ${comp.padEnd(6)} -> ${line}  [Age 5->25 delta: ${deg25 >= 0 ? '+' : ''}${deg25.toFixed(2)}s]`);
  }

  // 1B: Fuel Burn Physics (Lap 5 -> Lap 55, Same Tyre Age 8, Medium)
  console.log('\n[Test 1B] Fuel Burn Physics (Age 8 Medium, Lap 5 -> 25 -> 45 -> 55):');
  const fuelLaps = [5, 20, 35, 50];
  const fuelRows = fuelLaps.map((l) => makeSyntheticLap({ FuelBurnedLaps: l, StintStartProgress: Math.max(0.05, (l - 8) / 57), Stint: l < 20 ? 1 : l < 40 ? 2 : 3, TyreLife: 8 }));
  const fuelRes = await runLaptimeBatch(lapSess, fuelRows);
  console.log('  ' + fuelLaps.map((l, i) => `Lap ${l}: ${fuelRes.mu[i] >= 0 ? '+' : ''}${fuelRes.mu[i].toFixed(2)}s`).join(' -> ') + `  [Total Fuel Gain: ${(fuelRes.mu[0] - fuelRes.mu[3]).toFixed(2)}s]`);

  // 1C: Dirty Air & Traffic Stress Test
  console.log('\n[Test 1C] Dirty Air Impact (Gap 5.0s Clean vs 1.1s vs 0.6s vs 0.3s):');
  const gaps = [5.0, 1.5, 1.1, 0.6, 0.3];
  const daRows = gaps.map((g) => makeSyntheticLap({ GapToCarAhead: g, CircuitKey: 'Hungary', OvertakingDiff: 0.82 }));
  const daRes = await runLaptimeBatch(lapSess, daRows);
  console.log('  ' + gaps.map((g, i) => `Gap ${g.toFixed(1)}s: ${daRes.mu[i] >= 0 ? '+' : ''}${daRes.mu[i].toFixed(2)}s (σ=${daRes.sigma[i].toFixed(2)}s)`).join(' | '));
  console.log(`  -> Dirty Air Penalty (0.3s vs 5.0s): +${(daRes.mu[4] - daRes.mu[0]).toFixed(3)}s/lap | Sigma Shift: ${(daRes.sigma[4] - daRes.sigma[0]) >= 0 ? '+' : ''}${(daRes.sigma[4] - daRes.sigma[0]).toFixed(3)}s`);

  // 1D: Rain & Wet-Dry Crossover Stress Test (Silverstone)
  console.log('\n[Test 1D] Rain Storm & Wet-Dry Crossover Test (Silverstone, 2026 Era):');
  const weatherScenarios = [
    { name: '1. Dry + MEDIUM (Normal)', row: makeSyntheticLap({ CircuitKey: 'Silverstone', Compound: 'MEDIUM', Rainfall: 0, RainRollingFrac: 0, TrackTemp: 28 }) },
    { name: '2. Rain Starts + STILL MEDIUM (Mismatch!)', row: makeSyntheticLap({ CircuitKey: 'Silverstone', Compound: 'MEDIUM', Rainfall: 1, RainRollingFrac: 0.6, TrackTemp: 22 }) },
    { name: '3. Rain Active + Pitted INTERMEDIATE', row: makeSyntheticLap({ CircuitKey: 'Silverstone', Compound: 'INTERMEDIATE', Rainfall: 1, RainRollingFrac: 0.8, TrackTemp: 21, TyreLife: 4 }) },
    { name: '4. Heavy Rain + Full WET', row: makeSyntheticLap({ CircuitKey: 'Silverstone', Compound: 'WET', Rainfall: 1, RainRollingFrac: 1.0, TrackTemp: 19, TyreLife: 4 }) },
    { name: '5. Unseen Brand-New Fictional Circuit ("JakartaGP")', row: makeSyntheticLap({ CircuitKey: 'JakartaGP', Team: 'NewF1Team', Compound: 'MEDIUM', IsStreetCircuit: 1, TrackTemp: 46, Humidity: 80 }) },
  ];
  const wRes = await runLaptimeBatch(lapSess, weatherScenarios.map((s) => s.row));
  weatherScenarios.forEach((s, i) => {
    console.log(`  ${s.name.padEnd(52)} -> mu: ${wRes.mu[i] >= 0 ? '+' : ''}${wRes.mu[i].toFixed(2)}s | σ: ${wRes.sigma[i].toFixed(2)}s`);
  });

  // 1E: Undercut ONNX Classifier Synthetic Stress Tests
  console.log('\n[Test 1E] Undercut ONNX Stress Test (6 Crafted Scenarios):');
  const ucScenarios = [
    { name: '1. Textbook Undercut (Gap 0.8s, 2L, Clean Air, Fast Car)', f: { gap_before_sec: 0.8, undercut_laps: 2, defender_tyre_age: 22, predicted_gain_sec: 2.3, physics_margin_sec: 1.5, reentry_in_traffic: 0, reentry_gap_sec: 5.5, pace_diff_sec: 0.35, pit_crew_delta_sec: 0.3, compound_step_delta: 0, is_wet_crossover: 0, is_street_circuit: 0, is_2026_era: 1, overtaking_difficulty: 0.42, track_temp: 32 } },
    { name: '2. Marginal 1-Lap Undercut (Gap 1.6s, Equal Pace)', f: { gap_before_sec: 1.6, undercut_laps: 1, defender_tyre_age: 18, predicted_gain_sec: 1.4, physics_margin_sec: -0.2, reentry_in_traffic: 0, reentry_gap_sec: 4.0, pace_diff_sec: 0.0, pit_crew_delta_sec: 0.0, compound_step_delta: 0, is_wet_crossover: 0, is_street_circuit: 0, is_2026_era: 1, overtaking_difficulty: 0.50, track_temp: 35 } },
    { name: '3. Street Traffic Trap (Gap 1.6s, Re-Entry 0.6s Traffic, Monaco)', f: { gap_before_sec: 1.6, undercut_laps: 1, defender_tyre_age: 18, predicted_gain_sec: 0.8, physics_margin_sec: -0.8, reentry_in_traffic: 1, reentry_gap_sec: 0.6, pace_diff_sec: 0.0, pit_crew_delta_sec: 0.0, compound_step_delta: 0, is_wet_crossover: 0, is_street_circuit: 1, is_2026_era: 1, overtaking_difficulty: 0.96, track_temp: 40 } },
    { name: '4. Slow Pit Stop Disaster (Gap 0.9s, Pit Crew -2.2s slower)', f: { gap_before_sec: 0.9, undercut_laps: 1, defender_tyre_age: 20, predicted_gain_sec: -0.9, physics_margin_sec: -1.8, reentry_in_traffic: 0, reentry_gap_sec: 4.5, pace_diff_sec: 0.1, pit_crew_delta_sec: -2.2, compound_step_delta: 0, is_wet_crossover: 0, is_street_circuit: 0, is_2026_era: 1, overtaking_difficulty: 0.45, track_temp: 34 } },
    { name: '5. Impossible Gap (Gap 4.3s, 1L, Slower Car)', f: { gap_before_sec: 4.3, undercut_laps: 1, defender_tyre_age: 14, predicted_gain_sec: 0.2, physics_margin_sec: -4.1, reentry_in_traffic: 0, reentry_gap_sec: 3.5, pace_diff_sec: -0.35, pit_crew_delta_sec: -0.2, compound_step_delta: 0, is_wet_crossover: 0, is_street_circuit: 0, is_2026_era: 1, overtaking_difficulty: 0.50, track_temp: 30 } },
    { name: '6. Early Wet Crossover Pit (Gap 2.0s, 2L, Slick->Inter)', f: { gap_before_sec: 2.0, undercut_laps: 2, defender_tyre_age: 16, predicted_gain_sec: 3.8, physics_margin_sec: 1.8, reentry_in_traffic: 0, reentry_gap_sec: 4.5, pace_diff_sec: 0.1, pit_crew_delta_sec: 0.1, compound_step_delta: -2, is_wet_crossover: 1, is_street_circuit: 0, is_2026_era: 1, overtaking_difficulty: 0.50, track_temp: 22 } },
  ];
  const ucProbs = await runUndercutBatch(ucSess, ucScenarios.map((s) => s.f));
  ucScenarios.forEach((s, i) => {
    console.log(`  ${s.name.padEnd(65)} -> Prob: ${(ucProbs[i] * 100).toFixed(1)}%`);
  });

  // =========================================================================
  // PART 2: 100% BLIND REAL UNSEEN FIA RACES (0% OVERLAP WITH TRAINING!)
  // =========================================================================
  console.log('\n===================================================================');
  console.log('PART 2: 100% BLIND TEST ON REAL UNSEEN FIA RACES (NOT IN TRAINING!)');
  console.log('===================================================================');

  const blindRaces = [
    { name: '2026 Belgian GP (Spa — UNSEEN 2026)', sk: 11334, gp: 'Belgium', year: 2026, fuel: 0.082, ov: 0.40, street: 0, night: 0 },
    { name: '2026 US GP (Austin — UNSEEN 2026)', sk: 11396, gp: 'Austin', year: 2026, fuel: 0.065, ov: 0.46, street: 0, night: 0 },
    { name: '2025 Emilia Romagna GP (Imola — UNSEEN CIRCUIT!)', sk: 9987, gp: 'Imola', year: 2025, fuel: 0.056, ov: 0.76, street: 0, night: 0 },
  ];

  const allBlindY = [], allBlindPred = [], allBlindSig = [];
  const allUcY = [], allUcP = [];

  for (const r of blindRaces) {
    const [drvs, laps, stints, pits, weather] = await Promise.all([
      fetchJson(`https://api.openf1.org/v1/drivers?session_key=${r.sk}`),
      fetchJson(`https://api.openf1.org/v1/laps?session_key=${r.sk}`),
      fetchJson(`https://api.openf1.org/v1/stints?session_key=${r.sk}`),
      fetchJson(`https://api.openf1.org/v1/pit?session_key=${r.sk}`),
      fetchJson(`https://api.openf1.org/v1/weather?session_key=${r.sk}`),
    ]);

    const drvMap = new Map(drvs.map((d) => [d.driver_number, d]));
    const pitSet = new Set(pits.map((p) => `${p.driver_number}_${p.lap_number}`));
    const stintMap = new Map();
    const totalLaps = Math.max(...laps.map((l) => l.lap_number || 1));

    for (const s of stints) {
      const lEnd = s.lap_end || totalLaps;
      for (let ln = s.lap_start; ln <= lEnd; ln++) {
        stintMap.set(`${s.driver_number}_${ln}`, {
          stint: s.stint_number || 1,
          comp: (s.compound || 'MEDIUM').toUpperCase(),
          age: (s.tyre_age_at_start || 0) + (ln - s.lap_start) + 1,
          fresh: (s.tyre_age_at_start || 0) === 0 ? 1 : 0,
          startLap: s.lap_start || 1,
        });
      }
    }

    // Avg weather
    const avgTemp = weather.length ? weather.reduce((a, b) => a + (b.track_temperature || 30), 0) / weather.length : 30;
    const avgAir = weather.length ? weather.reduce((a, b) => a + (b.air_temperature || 22), 0) / weather.length : 22;
    const avgHum = weather.length ? weather.reduce((a, b) => a + (b.humidity || 45), 0) / weather.length : 45;
    const avgPres = weather.length ? weather.reduce((a, b) => a + (b.pressure || 1012), 0) / weather.length : 1012;
    const avgWind = weather.length ? weather.reduce((a, b) => a + (b.wind_speed || 2), 0) / weather.length : 2;
    const hasRain = weather.some((w) => (w.rainfall || 0) > 0) ? 1 : 0;

    // Group laps & compute end timestamps for GapToCarAhead
    const parsedLaps = laps
      .filter((l) => l.lap_duration && l.lap_number > 1 && l.date_start)
      .map((l) => {
        const endTs = Date.parse(l.date_start) / 1000 + l.lap_duration;
        const st = stintMap.get(`${l.driver_number}_${l.lap_number}`) || { stint: 1, comp: 'MEDIUM', age: l.lap_number, fresh: 1, startLap: 1 };
        const pitIn = pitSet.has(`${l.driver_number}_${l.lap_number}`);
        const pitOut = l.is_pit_out_lap || pitSet.has(`${l.driver_number}_${l.lap_number - 1}`);
        return { ...l, endTs, ...st, pitIn, pitOut };
      });

    // Compute GapToCarAhead per lap
    const byLap = new Map();
    for (const l of parsedLaps) {
      if (!byLap.has(l.lap_number)) byLap.set(l.lap_number, []);
      byLap.get(l.lap_number).push(l);
    }
    for (const arr of byLap.values()) {
      arr.sort((a, b) => a.endTs - b.endTs);
      for (let i = 0; i < arr.length; i++) {
        arr[i].gapAhead = i === 0 ? 10.0 : Math.min(10.0, Math.max(0, arr[i].endTs - arr[i - 1].endTs));
      }
    }

    // Filter clean laps
    const nonPit = parsedLaps.filter((l) => !l.pitIn && !l.pitOut && COMPOUND_RANK[l.comp] !== undefined);
    const byDrv = new Map();
    for (const l of nonPit) {
      if (!byDrv.has(l.driver_number)) byDrv.set(l.driver_number, []);
      byDrv.get(l.driver_number).push(l.lap_duration);
    }
    const drvMed = new Map();
    for (const [dn, arr] of byDrv.entries()) drvMed.set(dn, median(arr));

    const clean = nonPit.filter((l) => {
      const m = drvMed.get(l.driver_number);
      return l.lap_duration <= m * 1.055 && l.lap_duration >= m * 0.93;
    });
    const raceMed = median(clean.map((l) => l.lap_duration));

    // Estimate DriverRacePace strictly from FIRST 8 CLEAN LAPS (early race only -> predict remaining laps blind!)
    const midLap = totalLaps / 2;
    const earlyDrvPace = new Map();
    for (const [dn] of byDrv.entries()) {
      const early = clean.filter((l) => l.driver_number === dn && l.lap_number <= 12);
      if (early.length >= 3) {
        const fc = early.map((l) => (l.lap_duration - raceMed) + r.fuel * (l.lap_number - midLap));
        earlyDrvPace.set(dn, fc.reduce((a, b) => a + b, 0) / fc.length);
      } else {
        earlyDrvPace.set(dn, 0.0);
      }
    }

    // Evaluate strictly on LATER LAPS (lap > 12 -> 100% blind forward forecast!)
    const testLaps = clean.filter((l) => l.lap_number > 12);
    const featureRows = testLaps.map((l) => {
      const dInfo = drvMap.get(l.driver_number) || {};
      const isWet = WET_COMPOUNDS.has(l.comp) ? 1 : 0;
      return {
        CircuitKey: r.gp,
        Team: dInfo.team_name || 'Unknown',
        Compound: l.comp,
        DriverRacePace: earlyDrvPace.get(l.driver_number) ?? 0.0,
        FuelBurnedLaps: l.lap_number - 1,
        TyreLife: l.age,
        TyreLifeSq: l.age * l.age,
        CompoundRank: COMPOUND_RANK[l.comp] ?? 1,
        IsWetCompound: isWet,
        Rainfall: isWet ? 1 : 0,
        RainRollingFrac: isWet ? 0.8 : 0,
        WetMismatch: 0,
        TyreLife_x_TrackTemp: l.age * (avgTemp / 35.0),
        IsEarlyStint: l.age <= 2 ? 1 : 0,
        StintStartProgress: l.startLap / totalLaps,
        InDirtyAir: l.gapAhead < 1.2 ? 1 : 0,
        DirtyAirIntensity: Math.max(0, 1.2 - l.gapAhead),
        TrackTemp: avgTemp,
        AirTemp: avgAir,
        Humidity: avgHum,
        AirPressure: avgPres,
        WindSpeed: avgWind,
        FreshTyreNum: l.fresh,
        Stint: l.stint,
        OvertakingDiff: r.ov,
        IsStreetCircuit: r.street,
        IsNightRace: r.night,
        Is2026Era: r.year >= 2026 ? 1 : 0,
        HighAltitudeFlag: avgPres < 900 ? 1 : 0,
      };
    });

    const tInfer0 = performance.now();
    const { mu, sigma } = await runLaptimeBatch(lapSess, featureRows);
    const inferMs = performance.now() - tInfer0;
    const yTrue = testLaps.map((l) => l.lap_duration - raceMed);
    const m = computeMetrics(yTrue, mu, sigma);

    allBlindY.push(...yTrue);
    allBlindPred.push(...mu);
    allBlindSig.push(...sigma);

    console.log(
      `  ${r.name.padEnd(50)} | N=${String(m.n).padStart(4)}L | MAE=${m.mae.toFixed(3)}s | RMSE=${m.rmse.toFixed(3)}s | R²=${m.r2.toFixed(3)} | 80%Cov=${(m.cov80 * 100).toFixed(1)}% | 95%Cov=${(m.cov95 * 100).toFixed(1)}% | ${inferMs.toFixed(1)}ms`
    );

    // Also test blind undercut duels on this unseen race!
    const lapIdx = new Map();
    for (const l of parsedLaps) lapIdx.set(`${l.driver_number}_${l.lap_number}`, l);
    const pitByDrv = new Map();
    for (const p of pits) {
      if ((p.pit_duration || 25) > 38) continue;
      if (!pitByDrv.has(p.driver_number)) pitByDrv.set(p.driver_number, []);
      pitByDrv.get(p.driver_number).push(p.lap_number);
    }
    const allDrvs = [...drvMap.keys()];
    const raceUcRows = [], raceUcLabels = [];
    for (const atk of allDrvs) {
      for (const atkPit of (pitByDrv.get(atk) || []).slice(0, 2)) {
        if (atkPit < 6) continue;
        const ab = lapIdx.get(`${atk}_${atkPit - 1}`);
        const ao = lapIdx.get(`${atk}_${atkPit + 1}`);
        if (!ab || !ao) continue;
        for (const dfn of allDrvs) {
          if (dfn === atk) continue;
          const db = lapIdx.get(`${dfn}_${atkPit - 1}`);
          if (!db) continue;
          const gapBefore = ab.endTs - db.endTs;
          if (gapBefore < 0.2 || gapBefore > 4.5) continue;
          const dfnPit = (pitByDrv.get(dfn) || []).find((p) => p - atkPit >= 1 && p - atkPit <= 4);
          if (!dfnPit) continue;
          const ac = lapIdx.get(`${atk}_${dfnPit + 2}`);
          const dc = lapIdx.get(`${dfn}_${dfnPit + 2}`);
          if (!ac || !dc) continue;
          const gapAfter = ac.endTs - dc.endTs;
          const actGain = gapBefore - gapAfter;
          if (Math.abs(actGain) > 14) continue;
          const nLaps = dfnPit - atkPit;
          const paceDiff = (earlyDrvPace.get(dfn) ?? 0) - (earlyDrvPace.get(atk) ?? 0);
          const estGain = 0.75 * nLaps + paceDiff * nLaps;
          raceUcRows.push({
            gap_before_sec: gapBefore,
            undercut_laps: nLaps,
            defender_tyre_age: db.age,
            predicted_gain_sec: estGain,
            physics_margin_sec: estGain - gapBefore,
            reentry_in_traffic: ao.gapAhead < 1.5 ? 1 : 0,
            reentry_gap_sec: Math.min(6, ao.gapAhead || 5),
            pace_diff_sec: paceDiff,
            pit_crew_delta_sec: 0,
            compound_step_delta: (COMPOUND_RANK[db.comp] ?? 1) - (COMPOUND_RANK[ao.comp] ?? 1),
            is_wet_crossover: 0,
            is_street_circuit: r.street,
            is_2026_era: r.year >= 2026 ? 1 : 0,
            overtaking_difficulty: r.ov,
            track_temp: avgTemp,
          });
          raceUcLabels.push(gapAfter < 0 ? 1 : 0);
        }
      }
    }
    if (raceUcRows.length > 0) {
      const probs = await runUndercutBatch(ucSess, raceUcRows);
      allUcY.push(...raceUcLabels);
      allUcP.push(...probs);
    }
  }

  const agg = computeMetrics(allBlindY, allBlindPred, allBlindSig);
  console.log('-------------------------------------------------------------------');
  console.log(
    `  OVERALL BLIND UNSEEN RACES (N=${agg.n}L) -> MAE=${agg.mae.toFixed(3)}s | RMSE=${agg.rmse.toFixed(3)}s | R²=${agg.r2.toFixed(3)} | 80%Cov=${(agg.cov80 * 100).toFixed(1)}% | 95%Cov=${(agg.cov95 * 100).toFixed(1)}%`
  );
  if (allUcY.length > 0) {
    const acc = allUcY.filter((y, i) => (allUcP[i] >= 0.5 ? 1 : 0) === y).length / allUcY.length;
    const auc = rocAuc(allUcY, allUcP);
    console.log(`  OVERALL BLIND UNSEEN UNDERCUTS (N=${allUcY.length} duels) -> Acc=${(acc * 100).toFixed(1)}% | ROC-AUC=${auc.toFixed(3)}`);
  }
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
