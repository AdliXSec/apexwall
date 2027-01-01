/**
 * Head-to-Head Blind Showdown: ApexWall V3 (ResNet) vs V4 (PINN Monotonic + Entity Dropout)
 * -----------------------------------------------------------------------------------------
 * Runs BOTH exported ONNX models side-by-side on the EXACT same:
 *   1. Synthetic physics & monotonicity stress tests (L1..L30, Fuel, Dirty Air, Rain, Fictional Circuit)
 *   2. 100% Blind Real FIA Races NEVER seen during training by either V3 or V4!
 */

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import * as ort from 'onnxruntime-web';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const V3_DIR = path.resolve(__dirname, '../../backups/v3_model');
const V4_DIR = path.resolve(__dirname, '../../backend/data');

const COMPOUND_RANK = { SOFT: 0, MEDIUM: 1, HARD: 2, INTERMEDIATE: 3, WET: 4 };
const WET_COMPOUNDS = new Set(['INTERMEDIATE', 'WET']);

async function loadModelPack(dir, label) {
  const meta = JSON.parse(fs.readFileSync(path.join(dir, 'onnx_metadata.json'), 'utf-8'));
  const lapSess = await ort.InferenceSession.create(fs.readFileSync(path.join(dir, meta.laptime_resnet.file)));
  const ucSess = await ort.InferenceSession.create(fs.readFileSync(path.join(dir, meta.undercut_clf.file)));
  return { label, meta, lapMeta: meta.laptime_resnet, ucMeta: meta.undercut_clf, lapSess, ucSess };
}

async function runLaptimeBatch(pack, rows) {
  const { lapMeta, lapSess } = pack;
  const n = rows.length;
  const fCount = lapMeta.num_features.length;
  const xNum = new Float32Array(n * fCount);
  const xCir = new BigInt64Array(n);
  const xTeam = new BigInt64Array(n);
  const xComp = new BigInt64Array(n);

  for (let i = 0; i < n; i++) {
    const r = rows[i];
    for (let j = 0; j < fCount; j++) {
      xNum[i * fCount + j] = Number(r[lapMeta.num_features[j]] ?? 0);
    }
    xCir[i] = BigInt(lapMeta.circuit_vocab[r.CircuitKey] ?? 0);
    xTeam[i] = BigInt(lapMeta.team_vocab[r.Team] ?? 0);
    xComp[i] = BigInt(lapMeta.compound_vocab[r.Compound] ?? 0);
  }

  const t0 = performance.now();
  const out = await lapSess.run({
    x_num: new ort.Tensor('float32', xNum, [n, fCount]),
    x_cir: new ort.Tensor('int64', xCir, [n]),
    x_team: new ort.Tensor('int64', xTeam, [n]),
    x_comp: new ort.Tensor('int64', xComp, [n]),
  });
  return {
    mu: Array.from(out.mu.data),
    sigma: Array.from(out.sigma.data),
    ms: performance.now() - t0,
  };
}

async function runUndercutBatch(pack, rows) {
  const { ucMeta, ucSess } = pack;
  const n = rows.length;
  const fCount = ucMeta.features.length;
  const x = new Float32Array(n * fCount);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < fCount; j++) {
      x[i * fCount + j] = Number(rows[i][ucMeta.features[j]] ?? 0);
    }
  }
  const out = await ucSess.run({ x_features: new ort.Tensor('float32', x, [n, fCount]) });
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
  const pres = overrides.AirPressure ?? 1012;
  const mismatch = (!isWet && rain >= 0.5) || (isWet && rain === 0 && rainRoll < 0.15) ? 1 : 0;
  return {
    CircuitKey: overrides.CircuitKey ?? 'Bahrain',
    Team: overrides.Team ?? 'McLaren',
    Compound: comp,
    DriverRacePace: overrides.DriverRacePace ?? -0.4,
    FuelBurnedLaps: overrides.FuelBurnedLaps ?? 25,
    TyreLife: age,
    TyreLifeSq: age * age,
    CompoundRank: COMPOUND_RANK[comp] ?? 1,
    IsWetCompound: isWet,
    Rainfall: rain,
    RainRollingFrac: rainRoll,
    WetMismatch: overrides.WetMismatch ?? mismatch,
    TyreLife_x_TrackTemp: age * (temp / 35.0),
    IsEarlyStint: age <= 2 ? 1 : 0,
    StintStartProgress: overrides.StintStartProgress ?? Math.max(0.02, (25 - age) / 57),
    InDirtyAir: gap < 1.2 ? 1 : 0,
    DirtyAirIntensity: Math.max(0, 1.2 - gap),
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
    await new Promise((r) => setTimeout(r, 320));
    const res = await fetch(url, { headers: { 'User-Agent': 'ApexWall-Compare/4.0' } });
    if (res.ok) return await res.json();
    if (res.status === 429 || res.status >= 500) {
      await new Promise((r) => setTimeout(r, 2200 * (i + 1)));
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

function isMonotonic(arr) {
  for (let i = 1; i < arr.length; i++) {
    if (arr[i] <= arr[i - 1]) return false;
  }
  return true;
}

async function main() {
  const v3 = await loadModelPack(V3_DIR, 'V3');
  const v4 = await loadModelPack(V4_DIR, 'V4');
  console.log(`Loaded V3 (${v3.meta.pipeline_version}) vs V4 (${v4.meta.pipeline_version})\n`);

  // =========================================================================
  // PART 1: PHYSICS & MONOTONICITY STRESS TEST (V3 vs V4)
  // =========================================================================
  console.log('=========================================================================');
  console.log('PART 1: SYNTHETIC PHYSICS & MONOTONICITY AUDIT (V3 vs V4 PINN)');
  console.log('=========================================================================');

  const ages = [1, 5, 10, 15, 20, 25, 30];
  console.log('\n[1A] Tire Degradation Monotonicity (L1 -> L30, Bahrain Dry 30°C, Lap 25):');
  for (const comp of ['SOFT', 'MEDIUM', 'HARD']) {
    const rows = ages.map((a) => makeSyntheticLap({ CircuitKey: 'Bahrain', Compound: comp, TyreLife: a, FuelBurnedLaps: 25, TrackTemp: 30 }));
    const r3 = await runLaptimeBatch(v3, rows);
    const r4 = await runLaptimeBatch(v4, rows);
    const m3 = isMonotonic(r3.mu);
    const m4 = isMonotonic(r4.mu);
    console.log(`  ${comp} V3 (${m3 ? 'MONO OK ' : 'FAIL DIP'}): ${ages.map((a, i) => `L${a}:${r3.mu[i].toFixed(2)}`).join(' | ')}  [L5->30: ${(r3.mu[6] - r3.mu[1]).toFixed(2)}s]`);
    console.log(`  ${comp} V4 (${m4 ? 'MONO OK ' : 'FAIL DIP'}): ${ages.map((a, i) => `L${a}:${r4.mu[i].toFixed(2)}`).join(' | ')}  [L5->30: ${(r4.mu[6] - r4.mu[1]).toFixed(2)}s]`);
  }

  // 1B: Fuel Burn
  const fuelLaps = [5, 20, 35, 50];
  const fuelRows = fuelLaps.map((l) => makeSyntheticLap({ FuelBurnedLaps: l, StintStartProgress: Math.max(0.05, (l - 8) / 57), Stint: l < 20 ? 1 : l < 40 ? 2 : 3, TyreLife: 8 }));
  const f3 = await runLaptimeBatch(v3, fuelRows);
  const f4 = await runLaptimeBatch(v4, fuelRows);
  console.log('\n[1B] Fuel Burn Gain (Lap 5 -> Lap 50, Age 8 Medium):');
  console.log(`  V3: ${fuelLaps.map((l, i) => `L${l}:${f3.mu[i].toFixed(2)}s`).join(' -> ')} | Gain: ${(f3.mu[0] - f3.mu[3]).toFixed(2)}s`);
  console.log(`  V4: ${fuelLaps.map((l, i) => `L${l}:${f4.mu[i].toFixed(2)}s`).join(' -> ')} | Gain: ${(f4.mu[0] - f4.mu[3]).toFixed(2)}s`);

  // 1C: Dirty Air
  const gaps = [5.0, 1.1, 0.3];
  const daRows = gaps.map((g) => makeSyntheticLap({ GapToCarAhead: g, CircuitKey: 'Hungary', OvertakingDiff: 0.82 }));
  const d3 = await runLaptimeBatch(v3, daRows);
  const d4 = await runLaptimeBatch(v4, daRows);
  console.log('\n[1C] Dirty Air Penalty (Hungary, 0.3s vs 5.0s clean):');
  console.log(`  V3: +${(d3.mu[2] - d3.mu[0]).toFixed(3)}s/lap | σ: ${d3.sigma[0].toFixed(2)}s -> ${d3.sigma[2].toFixed(2)}s`);
  console.log(`  V4: +${(d4.mu[2] - d4.mu[0]).toFixed(3)}s/lap | σ: ${d4.sigma[0].toFixed(2)}s -> ${d4.sigma[2].toFixed(2)}s`);

  // 1D: Rain & Fictional Unseen Circuit ("JakartaGP")
  const scenarios = [
    { name: 'Dry MEDIUM (Silverstone)', row: makeSyntheticLap({ CircuitKey: 'Silverstone', Compound: 'MEDIUM', Rainfall: 0, RainRollingFrac: 0, TrackTemp: 28 }) },
    { name: 'Rain + MEDIUM (Mismatch!)', row: makeSyntheticLap({ CircuitKey: 'Silverstone', Compound: 'MEDIUM', Rainfall: 1, RainRollingFrac: 0.6, TrackTemp: 22 }) },
    { name: 'Rain + INTERMEDIATE', row: makeSyntheticLap({ CircuitKey: 'Silverstone', Compound: 'INTERMEDIATE', Rainfall: 1, RainRollingFrac: 0.8, TrackTemp: 21, TyreLife: 4 }) },
    { name: 'Heavy Rain + WET', row: makeSyntheticLap({ CircuitKey: 'Silverstone', Compound: 'WET', Rainfall: 1, RainRollingFrac: 1.0, TrackTemp: 19, TyreLife: 4 }) },
    { name: 'Fictional "JakartaGP" (<UNK>=0)', row: makeSyntheticLap({ CircuitKey: 'JakartaGP', Team: 'NewF1Team', Compound: 'MEDIUM', IsStreetCircuit: 1, TrackTemp: 46, Humidity: 80 }) },
  ];
  const w3 = await runLaptimeBatch(v3, scenarios.map((s) => s.row));
  const w4 = await runLaptimeBatch(v4, scenarios.map((s) => s.row));
  console.log('\n[1D] Rain Storm & Fictional Zero-Shot Circuit:');
  scenarios.forEach((s, i) => {
    console.log(`  ${s.name.padEnd(32)} | V3: ${w3.mu[i] >= 0 ? '+' : ''}${w3.mu[i].toFixed(2)}s (σ=${w3.sigma[i].toFixed(2)}) | V4: ${w4.mu[i] >= 0 ? '+' : ''}${w4.mu[i].toFixed(2)}s (σ=${w4.sigma[i].toFixed(2)})`);
  });

  // =========================================================================
  // PART 2: 100% BLIND REAL UNSEEN FIA RACES (HEAD-TO-HEAD V3 vs V4)
  // =========================================================================
  console.log('\n=========================================================================');
  console.log('PART 2: 100% BLIND REAL UNSEEN FIA RACES (NEVER IN V3 OR V4 TRAINING!)');
  console.log('=========================================================================');

  // Dynamically discover Imola 2024 & Zandvoort 2025 session keys too!
  const extraSessions = [
    ...(await fetchJson('https://api.openf1.org/v1/sessions?year=2024&location=Imola&session_name=Race')),
    ...(await fetchJson('https://api.openf1.org/v1/sessions?year=2025&location=Zandvoort&session_name=Race')),
  ];
  const imola24Sk = extraSessions.find((s) => s.year === 2024)?.session_key;
  const zand25Sk = extraSessions.find((s) => s.year === 2025)?.session_key;

  const blindRaces = [
    { name: '2026 Belgian GP (Spa — Unseen 2026)', sk: 11334, gp: 'Belgium', year: 2026, fuel: 0.082, ov: 0.40, street: 0, night: 0, unseenCir: false },
    { name: '2026 US GP (Austin — Unseen 2026)', sk: 11396, gp: 'Austin', year: 2026, fuel: 0.065, ov: 0.46, street: 0, night: 0, unseenCir: false },
    { name: '2025 Imola GP (UNSEEN CIRCUIT <UNK>=0!)', sk: 9987, gp: 'Imola', year: 2025, fuel: 0.056, ov: 0.76, street: 0, night: 0, unseenCir: true },
  ];
  if (imola24Sk) {
    blindRaces.push({ name: '2024 Imola GP (UNSEEN CIRCUIT <UNK>=0!)', sk: imola24Sk, gp: 'Imola', year: 2024, fuel: 0.056, ov: 0.76, street: 0, night: 0, unseenCir: true });
  }
  if (zand25Sk) {
    blindRaces.push({ name: '2025 Dutch GP (Zandvoort — Unseen 2025)', sk: zand25Sk, gp: 'Netherlands', year: 2025, fuel: 0.051, ov: 0.78, street: 0, night: 0, unseenCir: false });
  }

  const aggY = [], aggP3 = [], aggS3 = [], aggP4 = [], aggS4 = [];
  const ucY = [], ucP3 = [], ucP4 = [];

  for (const r of blindRaces) {
    const [drvs, laps, stints, pits, weather] = await Promise.all([
      fetchJson(`https://api.openf1.org/v1/drivers?session_key=${r.sk}`),
      fetchJson(`https://api.openf1.org/v1/laps?session_key=${r.sk}`),
      fetchJson(`https://api.openf1.org/v1/stints?session_key=${r.sk}`),
      fetchJson(`https://api.openf1.org/v1/pit?session_key=${r.sk}`),
      fetchJson(`https://api.openf1.org/v1/weather?session_key=${r.sk}`),
    ]);
    if (!laps.length) continue;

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

    const avgTemp = weather.length ? weather.reduce((a, b) => a + (b.track_temperature || 30), 0) / weather.length : 30;
    const avgAir = weather.length ? weather.reduce((a, b) => a + (b.air_temperature || 22), 0) / weather.length : 22;
    const avgHum = weather.length ? weather.reduce((a, b) => a + (b.humidity || 45), 0) / weather.length : 45;
    const avgPres = weather.length ? weather.reduce((a, b) => a + (b.pressure || 1012), 0) / weather.length : 1012;
    const avgWind = weather.length ? weather.reduce((a, b) => a + (b.wind_speed || 2), 0) / weather.length : 2;

    const parsedLaps = laps
      .filter((l) => l.lap_duration && l.lap_number > 1 && l.date_start)
      .map((l) => {
        const endTs = Date.parse(l.date_start) / 1000 + l.lap_duration;
        const st = stintMap.get(`${l.driver_number}_${l.lap_number}`) || { stint: 1, comp: 'MEDIUM', age: l.lap_number, fresh: 1, startLap: 1 };
        const pitIn = pitSet.has(`${l.driver_number}_${l.lap_number}`);
        const pitOut = l.is_pit_out_lap || pitSet.has(`${l.driver_number}_${l.lap_number - 1}`);
        return { ...l, endTs, ...st, pitIn, pitOut };
      });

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

    const yTrue = testLaps.map((l) => l.lap_duration - raceMed);
    const out3 = await runLaptimeBatch(v3, featureRows);
    const out4 = await runLaptimeBatch(v4, featureRows);
    const m3 = computeMetrics(yTrue, out3.mu, out3.sigma);
    const m4 = computeMetrics(yTrue, out4.mu, out4.sigma);

    aggY.push(...yTrue);
    aggP3.push(...out3.mu); aggS3.push(...out3.sigma);
    aggP4.push(...out4.mu); aggS4.push(...out4.sigma);

    const winner = m4.mae < m3.mae ? 'V4 WINS' : 'V3 WINS';
    console.log(`\n  ${r.name} (N=${m4.n}L) -> ${winner}`);
    console.log(`    V3: MAE=${m3.mae.toFixed(3)}s | RMSE=${m3.rmse.toFixed(3)}s | R²=${m3.r2.toFixed(3)} | 80%Cov=${(m3.cov80 * 100).toFixed(1)}% | 95%Cov=${(m3.cov95 * 100).toFixed(1)}% | ${out3.ms.toFixed(1)}ms`);
    console.log(`    V4: MAE=${m4.mae.toFixed(3)}s | RMSE=${m4.rmse.toFixed(3)}s | R²=${m4.r2.toFixed(3)} | 80%Cov=${(m4.cov80 * 100).toFixed(1)}% | 95%Cov=${(m4.cov95 * 100).toFixed(1)}% | ${out4.ms.toFixed(1)}ms`);

    // Blind Undercut Duels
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
      ucY.push(...raceUcLabels);
      ucP3.push(...(await runUndercutBatch(v3, raceUcRows)));
      ucP4.push(...(await runUndercutBatch(v4, raceUcRows)));
    }
  }

  const tot3 = computeMetrics(aggY, aggP3, aggS3);
  const tot4 = computeMetrics(aggY, aggP4, aggS4);
  console.log('\n=========================================================================');
  console.log(`OVERALL BLIND SCOREBOARD (N=${tot4.n} UNSEEN LAPS ACROSS ${blindRaces.length} RACES)`);
  console.log('=========================================================================');
  console.log(`  V3 ResNet : MAE=${tot3.mae.toFixed(3)}s | RMSE=${tot3.rmse.toFixed(3)}s | R²=${tot3.r2.toFixed(3)} | 80%Cov=${(tot3.cov80 * 100).toFixed(1)}% | 95%Cov=${(tot3.cov95 * 100).toFixed(1)}%`);
  console.log(`  V4 PINN   : MAE=${tot4.mae.toFixed(3)}s | RMSE=${tot4.rmse.toFixed(3)}s | R²=${tot4.r2.toFixed(3)} | 80%Cov=${(tot4.cov80 * 100).toFixed(1)}% | 95%Cov=${(tot4.cov95 * 100).toFixed(1)}%`);
  if (ucY.length > 0) {
    const acc3 = ucY.filter((y, i) => (ucP3[i] >= 0.5 ? 1 : 0) === y).length / ucY.length;
    const acc4 = ucY.filter((y, i) => (ucP4[i] >= 0.5 ? 1 : 0) === y).length / ucY.length;
    console.log(`  Undercut (N=${ucY.length} blind duels): V3 Acc=${(acc3 * 100).toFixed(1)}% AUC=${rocAuc(ucY, ucP3).toFixed(3)} | V4 Acc=${(acc4 * 100).toFixed(1)}% AUC=${rocAuc(ucY, ucP4).toFixed(3)}`);
  }
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
