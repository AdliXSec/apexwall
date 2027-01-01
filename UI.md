# UI.md — Spesifikasi Desain Antarmuka & Animasi Simulasi F1 (ApexWall)

> **Konsep Visual:** *Broadcast-Grade F1 Telemetry meets Interactive Pit Wall*  
> **Target Pengalaman:** Dalam 5 detik pertama membuka aplikasi, juri langsung melihat mobil-mobil F1 melesat halus di peta sirkuit asli dan memahami secara visual dampak keputusan *pit stop* tanpa harus membaca manual panjang.

---

## 1. Filosofi Desain & Identitas Visual

Aplikasi ini dirancang dengan gaya **Precision Motorsport Telemetry**—terinspirasi dari layar *pit wall* tim Formula 1 dan grafis siaran resmi *F1 TV*, namun disederhanakan agar audiens non-teknis tetap mudah mencerna keputusan utamanya.

### Prinsip Utama UI
1. **Visual-First Storytelling:** Peta sirkuit dengan animasi mobil F1 berada tepat di tengah sebagai pusat perhatian (*hero canvas*).
2. **Decision Over Raw Numbers:** Angka statistik selalu didampingi interpretasi warna yang konsisten (Hijau = Untung / *Clean Air*, Merah = Rugi / *Traffic Trap*, Cyan = Skenario Simulasi *Ghost Car*).
3. **Zero Layout Jitter:** Semua angka waktu lap, gap (`+1.428s`), dan kecepatan wajib memakai *tabular monospace numerals* (`font-variant-numeric: tabular-nums`) agar tidak bergeser kiri-kanan saat animasi berjalan.
4. **Instant "Aha!" Presets:** Menyediakan tombol skenario 1-klik di bagian atas agar juri langsung bisa menyaksikan kasus nyata (*Undercut berhasil* vs *Jebakan Traffic*).

---

## 2. Design Tokens (Warna, Tipografi & Spasi)

### 2.1 Palet Warna (*Dark Carbon Pit Wall*)

| Token | Hex | Kegunaan |
| :--- | :--- | :--- |
| `--bg-canvas` | `#090C12` | Latar belakang utama halaman (*deep carbon*) |
| `--bg-panel` | `#111622` | Permukaan panel/kartu *pit wall* |
| `--bg-elevated` | `#182032` | Kartu aktif, dropdown, kontrol interaktif |
| `--border-subtle` | `#232D42` | Garis pemisah panel dan grid halus |
| `--text-primary` | `#F3F6FC` | Judul, nama pembalap, nilai KPI utama |
| `--text-secondary` | `#94A3B8` | Label metrik, keterangan sekunder |
| `--accent-ghost` | `#00E0FF` | **Electric Cyan** — khusus mobil **Simulated Ghost Car** & garis strategi simulasi |
| `--accent-actual` | `#F97316` | **Signal Orange** (atau warna tim asli) — referensi mobil **Actual Strategy** |
| `--status-optimal` | `#00E599` | **Telemetry Emerald** — *Undercut Viable*, *Clean Air*, posisi naik |
| `--status-warning` | `#FFB020` | **Track Amber** — *Marginal*, mendekati *Tire Cliff*, *Virtual Safety Car* |
| `--status-danger` | `#FF3B5C` | **Pit Crimson** — *Traffic Trap / Dirty Air*, *Undercut Failed*, posisi turun |

### 2.2 Warna Resmi Kompon Ban F1 (Wajib Konsisten di Semua Elemen)
- **SOFT (`S`):** `#FF2E43` (Cincin Merah)
- **MEDIUM (`M`):** `#FFD12E` (Cincin Kuning)
- **HARD (`H`):** `#F8FAFC` (Cincin Putih)

### 2.3 Tipografi
- **Display / Motorsport Header:** `Chakra Petch` (Bold/SemiBold) — kesan teknis, tajam, dan cepat.
- **UI Body & Race Engineer Brief:** `Inter` (Regular/Medium/SemiBold) — keterbacaan maksimal untuk teks rekomendasi.
- **Telemetry Numbers & Timing Tower:** `JetBrains Mono` (`tabular-nums`) — untuk `01:34.218`, `+0.642s`, `LAP 19/57`.

---

## 3. Arsitektur Layout (Desktop 1440px+ Command Center)

### 3.1 Wireframe Utama — Tab `Pit Wall Simulator`

```text
+---------------------------------------------------------------------------------------------------+
| [APEXWALL]  GP: [Bahrain 2024 v]  Driver: [NOR #4 v]  Rival: [LEC #16 v]   [Presets: 1 | 2 | 3]  |
|             Tabs: (• Pit Wall Simulator)  (Strategy Heatmap)  (Model & Validation)   [⚡ Optimal] |
+---------------------------------------------------------------------------------------------------+
|  KIRI (27%)                  |  TENGAH — HERO (47%)                          |  KANAN (26%)       |
|  STRATEGY & ENGINEER BRIEF   |  LIVE ANIMATED F1 CIRCUIT SIMULATION (60 FPS) |  LIVE TIMING TOWER |
|                              |                                               |                    |
|  +------------------------+  |  [LAP 19/57] [GREEN FLAG]  [SIM: P3 (+2 ▲)]   |  POS DRV  TYRE GAP |
|  | 🟢 BOX LAP 19          |  |                                               |  P1  VER  [M 19] L |
|  | UNDERCUT VIABLE (78%)  |  |             .-=====-.    [DRS ZONE]           |  P2  PER  [M 19] +4|
|  | • Keluar di CLEAN AIR  |  |          .-'  (VER)  '-.                      |  P3★ SIM  [H  1] +8|
|  | • +1.9s di depan LEC   |  |         /               \  <-- 🏎️ Ghost Cyan  |  P3  LEC  [M 19] +9|
|  | • Hindari Tire Cliff   |  |        |  [PIT LANE]     | <-- 🏎️ Actual Car  |  P4  SAI  [H  3] +9|
|  +------------------------+  |        |   ===|BOX|===   |                    |  P5  NOR* [S 19]+11|
|                              |         \    (NOR->PIT) /                     |  P6  RUS  [H  2]+13|
|  PIT WINDOW CONTROLS         |          '-.         .-'                      |  ...               |
|  Target Pit Lap: [Lap 19]    |             '-=====-'                         |  (Scrollable P1-20)|
|  |---[====●====]---[xxx]-|   |       [Legenda: 🏎️ Actual | 👻 Sim | ⚠️ Dirty] |                    |
|      ^Optimal   ^Traffic     |                                               |  +---------------+ |
|                              |  +-----------------------------------------+  |  | RE-ENTRY RADAR| |
|  Next Compound:              |  | [▶/⏸] [⏮ -5L] [🎯 Jump to Pit] [2x|5x|10x] |  | Ahead: SAI    | |
|  [(S) Soft] [(M) Med] [●(H)] |  | Lap 1 =======●================= Lap 57  |  | Gap: +2.4s    | |
|                              |  +-----------------------------------------+  |  | 🟢 CLEAN AIR  | |
|  [x] Rival Covers Next Lap   |                                               |  +---------------+ |
|  [ ] Safety Car on Lap [__]  |                                               |                    |
|                              |                                               |                    |
|  [▸] Advanced What-If Lab    |                                               |                    |
|      (Car Pace/Wear/Pit Time)|                                               |                    |
|                              |                                               |                    |
|  KPI RINGKAS                 |                                               |                    |
|  [Win/Gain: 78%] [ΔPos: +2]  |                                               |                    |
|  [Re-Entry: P6]  [Pit:22.4s] |                                               |                    |
+---------------------------------------------------------------------------------------------------+
|  LOWER ANALYTICS DECK (3 Kartu Grafik Interaktif Sejajar)                                         |
|  +----------------------------+ +----------------------------+ +-------------------------------+  |
|  | 1. TIRE DEGRADATION MODEL  | | 2. GAP-TO-RIVAL RACE TRACE | | 3. MONTE CARLO DISTRIBUTION   |  |
|  | Kurva Fuel-Corrected Deg   | | Garis Actual vs Sim (Cyan) | | Histogram Probabilitas Posisi |  |
|  | + Penanda Zona Tire Cliff  | | + Garis Vertikal Pit Lap   | | P2: 14% | P3: 64% | P4: 22%   |  |
|  +----------------------------+ +----------------------------+ +-------------------------------+  |
+---------------------------------------------------------------------------------------------------+
```

### 3.2 Tab Tambahan
1. **Tab `Strategy Heatmap` (P1 / Opsional Kuat):**
   - Matriks 2D warna (sumbu X = Lap Pit `L10..L35`, sumbu Y = Kompon `S/M/H`) menunjukkan *Expected Race Time Gain* dan menandai sel optimal secara otomatis. Klik sel mana pun → langsung melompat ke simulasi animasi dengan strategi tersebut!
2. **Tab `Model & Validation` (P0 — Wajib untuk Juri!):**
   - 3 Kartu Metrik Validasi Besar: `Lap-Time MAE (s)`, `Lap-Time RMSE (s)`, `Historical Undercut Backtest Accuracy (%)`.
   - Penjelasan visual 3 langkah metodologi: *Raw Lap Times → Fuel Correction → Piecewise Tire Degradation + Monte Carlo*.
   - Tabel perbandingan karakteristik degradasi & *pit loss* antar 4 sirkuit.

---

## 4. Desain Detail: Animasi Simulasi Mobil F1 (60 FPS Engine)

Ini adalah fitur visual andalan agar aplikasi terasa hidup dan benar-benar seperti *software* tim balap sungguhan.

### 4.1 Geometri Lintasan Asli (*Real GPS Track Geometry*)
- Tidak menggunakan oval generik—lintasan digambar dari **koordinat GPS `(X, Y)` asli `FastF1`** yang sudah dinormalisasi ke kotak kanvas dengan mempertahankan rasio aspek (*aspect ratio*) dan margin aman.
- **Lapisan Rendering Sirkuit (dari bawah ke atas):**
  1. *Subtle Ambient Track Glow:* Cahaya tipis biru/abu di balik lintasan.
  2. *Asphalt Surface:* Garis tebal `#1E2636` berujung membulat (`lineJoin: 'round'`) dengan pinggiran *kerb* tipis `#334155`.
  3. *Racing Line & DRS Zones:* Garis tipis putus-putus di tengah lintasan; segmen zona DRS disorot warna hijau redup `#00E59933` dengan label kecil `DRS`.
  4. *Pit Lane Track:* Jalur cabang khusus yang terpisah di sisi dalam/luar area garis Start/Finish (diekstrak dari *pit-in / pit-out lap* asli atau spline sejajar sisi dalam trek lurus utama) dengan kotak kecil `PIT BOX`.
  5. *Start/Finish Line:* Motif kotak-kotak hitam-putih (*chequered*) tegak lurus lintasan pada $s = 0$.

### 4.2 Visualisasi & Gerakan Mobil F1 (*Custom Top-Down F1 Car Sprite*)
Alih-alih hanya menggambar lingkaran/titik membosankan, setiap mobil digambar secara prosedural di **HTML5 Canvas** sebagai **siluet mobil F1 top-down mini** (sayap depan, bodi ramping, 4 roda ban berwarna sesuai kompon aktif, dan sayap belakang):

- **Rotasi Halus Mengikuti Tikungan (*Heading Vector*):**
  Sudut mobil dihitung setiap frame dari vektor tangen lintasan:
  $$\theta(s) = \operatorname{atan2}\big(y(s + \delta) - y(s),\; x(s + \delta) - x(s)\big)$$
  sehingga hidung mobil selalu mengarah tepat mengikuti kurva tikungan sirkuit.
- **Kecepatan Realistis Berbasis Profil Kecepatan Asli (*Speed Profile Interpolation*):**
  Lintasan tidak dijalankan dengan kecepatan seragam! Pipeline Python menyimpan **profil kecepatan ternormalisasi** $v(s)$ dari telemetri lap asli (sehingga mobil **benar-benar melambat saat masuk tikungan tajam/hairpin dan melesat cepat di trek lurus**). Posisi $s(t)$ dipetakan menggunakan tabel *cumulative time fraction* terhadap panjang lintasan.
- **Hierarki Visual 3 Jenis Mobil di Sirkuit:**
  1. **18 Mobil Lainnya (Konteks Balapan):** Ukuran sedikit lebih kecil, warna tim dengan opasitas `70%`, label 3 huruf halus (hanya tampil penuh jika sedang dekat dengan mobil fokus agar layar tidak penuh sesak).
  2. **Mobil Fokus — Strategi Aktual (`ACTUAL`):** Ukuran penuh, warna tim solid terang, cincin ban sesuai kompon aktual, label pil tebal (misal `NOR`).
  3. **Mobil Simulasi — Strategi Pengguna (`SIM GHOST`):**
     - Digambar dengan **efek neon berpendar Electric Cyan (`#00E0FF`)** + jejak ekor cahaya pendek (*motion trail*) di belakang sayap belakang!
     - Saat strategi pengguna sama dengan strategi asli, *Ghost Car* menyatu di atas mobil asli. Begitu pengguna menggeser *Pit Lap Slider*, *Ghost Car* **langsung memisah**—misalnya berbelok masuk *Pit Lane* lebih awal, berhenti sejenak di *Pit Box* dengan indikator melingkar (`PIT 2.4s`), lalu melesat keluar di lintasan utama dengan ban baru!

### 4.3 Efek Visual Taktis (*Tactical HUD Overlays on Canvas*)
1. **Pit Lane Entry & Box Animation:** Ketika mobil memasuki lap *pit*, jalurnya otomatis berpindah dari lintasan utama ke spline *Pit Lane*, kecepatannya turun (simulasi *pit limiter* 80 km/h), lalu muncul tag kecil berdenyut `BOXING... 2.4s` di *pit box* sebelum keluar kembali ke trek.
2. **Delta Tether Line (Garis Penghubung Actual vs Ghost):** Saat *Ghost Car* dan *Actual Car* terpisah cukup dekat (masih dalam 1 lap), muncul garis putus-putus cyan samar atau badge mengambang yang menunjukkan keunggulan waktu secara *live* (misal `+2.84s FASTER`).
3. **Dirty Air / Traffic Radar Pulse:** Jika *Ghost Car* keluar pit atau melaju dalam jarak $< 1,2$ detik tepat di belakang mobil yang lebih lambat, muncul **cincin radar merah-oranye berdenyut** di antara kedua mobil disertai label kecil `⚠️ DIRTY AIR (-0.4s/lap)`.
4. **Overtake Flash:** Ketika *Ghost Car* berhasil menyalip rival target (*Undercut Complete!*), muncul kilatan singkat warna hijau emerald + notifikasi *toast* kecil di pojok atas kanvas: **`UNDERCUT COMPLETED ON LEC (+1 POS)`**.

---

## 5. Micro-Interactions & Pengalaman Pengguna (UX)

### 5.1 Smart Pit-Lap Slider (Bukan Slider Polos!)
Rel *slider* pemilihan lap pit (misal Lap 10 hingga Lap 40) langsung diberi **pita warna mikro (*micro-heatmap bar*)** di belakang *thumb*:
- Zona **Hijau:** Rentang *optimal pit window* (keluar di *clean air*, ban awet).
- Zona **Merah:** Lap yang mengakibatkan mobil keluar tepat di tengah *traffic* / *DRS train*.
- Penanda garis kecil: `Actual Pit (L21)` agar pengguna langsung tahu posisi strategi asli di dunia nyata.

### 5.2 Panel *Advanced What-If Lab* (Uji Sensitivitas Spek Mobil, Lintasan & Kru Pit)
Agar tampilan awal tetap bersih bagi juri non-teknis namun tetap mendalam bagi juri teknis, parameter lanjutan disimpan di akordeon **`[▸] Advanced What-If Lab`** di panel kiri (tertutup secara *default*):

- **Car Pace Upgrade Offset (`-0.50s` s/d `+0.50s / lap`):** Menguji dampak *upgrade* aerodinamika/mesin mobil (atau penurunan performa akibat kerusakan sayap).
- **Tire Wear / Track Temp Multiplier (`0.70x` s/d `1.40x`):** Menguji kondisi aspal lebih dingin/panas atau sasis yang lebih boros/irit ban.
- **Pit Stop Execution Time (`2.0s` s/d `6.0s`):** Menguji ketahanan strategi jika kru pit mengalami *slow pit stop* (misal baut macet 4,8 detik) — langsung terlihat juga pada durasi berhenti *Ghost Car* di *Pit Box* animasi!
- **Indikator Integritas Data:** Setiap *slider* menampilkan tag kecil nilai asli (misal `FIA Baseline: 2.4s`). Jika ada parameter yang diubah, muncul lencana `CUSTOM OVERRIDE` warna Amber + tombol **`↺ Reset to Empirical`** agar selalu jelas batas antara data asli dan skenario uji.

### 5.3 Kontrol Pemutar Simulasi (*Race Playback Controls*)
- **Play / Pause** (`Spacebar` shortcut).
- **Speed Selector:** `1x` (real-time-ish), `3x` (nyaman ditonton), `6x` (default — dinamis & cepat), `12x` (ringkasan cepat seluruh balapan).
- **Tombol Pintas `🎯 Jump to Pit Window`:** Langsung melompatkan waktu simulasi ke **1,5 lap sebelum *pit stop* pertama** antara *Actual* atau *Simulated* — memastikan juri langsung menyaksikan momen paling seru tanpa harus menunggu dari Lap 1!

### 5.4 Edukasi Non-Teknis (*Zero-Jargon Friendly*)
- Setiap istilah kunci (*Undercut*, *Fuel-Corrected*, *Tire Cliff*, *Dirty Air*, *Monte Carlo*) dilengkapi ikon `?` halus; saat di-hover, muncul *tooltip* 1–2 kalimat sederhana yang mudah dipahami oleh juri maupun penonton awam.
- **Race Engineer Brief Card** selalu memformat output menjadi 3 baris terstruktur:
  1. **Verdict (Aksi):** Misal `BOX LAP 19 → SWITCH TO HARD`
  2. **Why (Alasan Data):** Misal `Keluar di P6 dengan udara bersih (+2,4s dari mobil depan) dan memangkas 1,9s terhadap LEC.`
  3. **Risk (Risiko Statistik):** Misal `Simulasi 500x Monte Carlo memberi 78% peluang undercut sukses; risiko pit lambat rendah.`

### 5.5 Responsivitas & Performa
- **Desktop (>= 1280px):** Layout penuh 3 kolom Command Center (pengalaman terbaik untuk demo & juri).
- **Tablet / Layar Kecil (< 1280px):** Kolom tersusun vertikal rapi dengan urutan prioritas: *Engineer Brief + Controls → Animated Circuit Canvas → Timing Tower → Analytics Charts*.
- **Canvas Crispness:** Menggunakan `window.devicePixelRatio` (*DPR scaling*) sehingga mobil F1, garis lintasan, dan teks di dalam Canvas tetap super tajam di layar Retina/HiDPI.

---

## 6. Struktur Komponen Frontend (`/web/src`)

```text
web/src/
├── types/
│   └── race.ts                   # Tipe data TrackPoint, DriverLap, ModelParams, SimResult
├── engine/
│   ├── degradationModel.ts       # Evaluasi kurva fuel-corrected & tire cliff
│   ├── strategySimulator.ts      # Simulasi counterfactual lap-by-lap + deteksi traffic/dirty air
│   ├── monteCarlo.ts             # Runner 500-1000 iterasi cepat (< 15ms) untuk probabilitas
│   ├── strategyOptimizer.ts      # Pemindai grid (Pit Lap x Compound) untuk tombol Auto-Optimal
│   └── trackRenderer.ts          # HTML5 Canvas 60 FPS: lintasan, pit lane, mobil F1 & efek glow
├── components/
│   ├── TopBar.tsx                # Selector GP, Driver, Rival, Preset 1-klik, & Tab navigasi
│   ├── EngineerBriefCard.tsx     # Kartu rekomendasi bahasa non-teknis (BOX / STAY OUT)
│   ├── StrategyControls.tsx      # Smart Pit-Lap Slider, Compound Picker, Safety Car toggles
│   ├── AdvancedWhatIfLab.tsx     # Akordeon uji sensitivitas (Car Pace, Tire Wear, Pit Crew Time)
│   ├── CircuitCanvas.tsx         # Wrapper React untuk Canvas 60 FPS + Playback HUD Bar
│   ├── TimingTower.tsx           # Papan posisi P1-P20 real-time + Re-Entry Traffic Radar
│   ├── DegradationChart.tsx      # Grafik kurva keausan ban & zona Tire Cliff
│   ├── RaceTraceChart.tsx        # Grafik gap-to-rival Actual vs Simulated
│   ├── MonteCarloChart.tsx       # Grafik distribusi probabilitas posisi finis
│   ├── StrategyHeatmap.tsx       # Matriks optimasi Pit Lap x Kompon
│   └── ValidationDashboard.tsx   # Tab khusus metrik MAE/RMSE & Historical Backtest
└── App.tsx
```

---

## 7. Checklist Kualitas UI Sebelum Submit
- [ ] Animasi mobil F1 berjalan mulus **60 FPS** di Chrome/Edge tanpa *stutter* saat *slider* digeser.
- [ ] Mobil F1 berotasi rapi mengikuti tikungan, masuk *pit lane* saat lap pit, dan *Ghost Car Cyan* terlihat jelas kontras dengan mobil *Actual*.
- [ ] Tombol **`🎯 Jump to Pit Window`** dan **3 Preset Skenario** langsung bekerja tanpa error.
- [ ] Angka telemetri tidak bergetar (*tabular-nums* aktif) dan tidak ada teks yang bertumpuk di atas peta sirkuit.
- [ ] Warna kompon ban (`S` merah, `M` kuning, `H` putih) dan warna status (Hijau/Kuning/Merah/Cyan) konsisten 100% di seluruh layar.
