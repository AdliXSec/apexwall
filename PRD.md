# PRD — ApexWall: F1 Pit-Window & Undercut Strategy Simulator

> **Kompetisi:** AQX Sports Analytics Data Bowl 5.0 (Open-Source)  
> **Deadline:** 5 Januari 2027, 15:00 WIB (GMT+7)  
> **Status:** Blueprint Final — Siap Eksekusi (Sprint 3,5 Hari)

---

## 1. Ringkasan Eksekutif

**ApexWall** adalah aplikasi web analitik strategi balap Formula 1 (*open-source*) yang mengubah data telemetri resmi FIA (`FastF1`) menjadi **simulator pengambilan keputusan *pit stop* secara *real-time***.

Alih-alih sekadar menampilkan statistik deskriptif atau prediksi pemenang yang pasif, ApexWall bertindak sebagai **Pit Wall Decision Engine** yang bersifat **preskriptif (*what-if*)**: pengguna dapat menggeser lap *pit stop*, memilih kompon ban berikutnya, dan langsung melihat simulasi animasi mobil F1 di sirkuit GPS asli—lengkap dengan perhitungan degradasi ban yang dikoreksi bahan bakar, deteksi jebakan *traffic* saat keluar pit, probabilitas sukses *undercut* berbasis Monte Carlo, serta rekomendasi taktis dalam bahasa non-teknis.

### Penyelarasan dengan 3 Kriteria Penilaian Juri AQX 5.0

| Kriteria Juri | Bagaimana ApexWall Menjawabnya |
| :--- | :--- |
| **1. Practical Application** | Menyelesaikan keputusan paling krusial bagi *Race Strategist* & *Race Engineer*: **kapan tepat waktunya masuk pit (*box*)** untuk melakukan *undercut* tanpa terjebak di belakang mobil lambat (*traffic/DRS train*). |
| **2. Analytical Insight** | Menerapkan *fuel-corrected tire degradation modeling*, *traffic/dirty-air penalty estimation*, simulasi *counterfactual ghost car*, dan **Monte Carlo uncertainty simulation** (500–1.000 iterasi) dengan validasi objektif (RMSE, MAE, dan *Historical Undercut Backtest*). |
| **3. Data Presentation** | Visualisasi *Pit Wall* modern dengan **animasi 2D mobil F1 60 FPS** di peta sirkuit GPS asli, grafik degradasi & *race trace* interaktif, serta **Race Engineer Brief** yang menerjemahkan hasil matematika menjadi 3 kalimat aksi sederhana bagi audiens non-teknis. |

---

## 2. Masalah di Dunia Nyata & Target Pengguna

### 2.1 Masalah Inti (*Problem Statement*)
Di era Formula 1 modern, mobil dengan kecepatan mentah terbaik pun sering kehilangan kemenangan atau podium hanya karena **salah 1–2 lap saat masuk *pit stop***:
1. **Terlalu Cepat Masuk Pit:** Ban baru cepat habis sebelum garis finis (*tire cliff*), atau pembalap keluar di tengah rombongan mobil lambat (*DRS train*) sehingga keunggulan ban baru terbuang percuma di udara kotor (*dirty air*).
2. **Terlalu Lambat Masuk Pit:** Lawan di belakang masuk lebih dulu (*undercut*), melaju 1,5–2,5 detik lebih cepat per lap dengan ban baru, dan berhasil menyalip saat kita baru keluar pit.
3. **Bias Data Mentah:** Melihat *lap time* mentah saja menipu—karena bensin berkurang setiap lap (mobil makin ringan dan cepat), efek keausan ban (*degradation*) sering tersamarkan jika tidak dikoreksi secara statistik.

### 2.2 Target Pengguna (*Personas*)
- **Utama — Race Strategist / Race Engineer:** Membutuhkan evaluasi cepat *pit window* optimal, risiko *traffic* saat *re-entry*, dan probabilitas keberhasilan *undercut*.
- **Sekunder — Juri / Stakeholder Non-Teknis & Broadcast Analyst:** Membutuhkan penjelasan visual instan ("kenapa masuk di Lap 19 lebih baik daripada Lap 23?") tanpa harus mengerti rumus regresi.

### 2.3 Mini Kamus F1 (Referensi Domain untuk Tim & Dokumentasi)
- **Kompon Ban:** `SOFT` (Merah — paling cepat, paling cepat aus), `MEDIUM` (Kuning — seimbang), `HARD` (Putih — paling awet, *pace* awal lebih pelan).
- **Pit Loss:** Total waktu tambahan yang hilang saat masuk *pit lane*, ganti ban, dan keluar lagi (~19–25 detik tergantung sirkuit saat *Green Flag*, turun jadi ~10–13 detik saat *Safety Car*).
- **Undercut:** Strategi masuk pit *lebih dulu* dari lawan di depan agar memanfaatkan kecepatan ban baru untuk menyalipnya saat ia masuk pit 1–2 lap kemudian.
- **Overcut:** Strategi bertahan lebih lama di lintasan saat lawan masuk pit (efektif jika lawan terjebak *traffic* atau ban baru butuh waktu pemanasan).
- **Clean Air vs Traffic (Dirty Air):** *Clean Air* = depan kosong, bisa melaju kecepatan maksimal; *Traffic* = berada $< 1,2$ detik di belakang mobil lebih lambat sehingga kehilangan aerodinamika (*dirty air*) dan tertahan kecepatannya.

---

## 3. Sumber Data & Arsitektur Pipeline Analitik

### 3.1 Sumber Data (100% Gratis & Resmi)
- **Library:** `FastF1` (Python) — mengambil data resmi FIA *timing*, telemetri mobil (koordinat GPS `X, Y`, kecepatan `Speed`), kompon ban, umur ban (`TyreLife`), status lintasan (`TrackStatus`), suhu trek (`TrackTemp`), dan waktu pit (`PitInTime`, `PitOutTime`).
- **Kurasi 4 Sirkuit Berkarakter Berbeda** (dari musim terbaru yang stabil tersedia di `FastF1`, misal musim 2024/2025):
  1. **Bahrain Grand Prix (Sakhir):** Degradasi ban sangat tinggi → surga bagi strategi *undercut*.
  2. **Hungarian Grand Prix (Hungaroring):** Sulit menyalip → jebakan *traffic* & *track position* sangat menentukan.
  3. **Spanish Grand Prix (Barcelona):** Aspal panas (>40°C) + tikungan kecepatan tinggi + seluruh 3 kompon kering (Soft/Medium/Hard) terpakai 100% tanpa gangguan hujan/SC.
  4. **Italian Grand Prix (Monza):** *Pit loss* besar (~24 detik) & *DRS train* kuat → sangat menarik untuk simulasi *overcut vs undercut*.

> **Strategi Performa Web:** Data mentah `FastF1` diproses dan dimodelkan di Python secara *offline* (tersimpan di folder `/pipeline`), lalu diekspor menjadi bundle JSON terkompresi (`/web/public/data/*.json`). Hasilnya: aplikasi web terbuka **instan (< 1 detik)** di browser juri tanpa risiko *timeout* API.

### 3.2 Pembersihan Data (*Data Cleaning* Ilmiah)
Untuk mencegah model degradasi ban tercemar *noise*, pipeline Python wajib menyaring lap dengan aturan ketat:
- Hanya memakai lap berstatus akurat (`IsAccurate == True`).
- Membuang `LapNumber == 1` (efek *standing start* dan kepadatan awal).
- Membuang *in-lap* (`PitInTime.notna()`) dan *out-lap* (`PitOutTime.notna()`).
- Membuang lap di bawah `Safety Car`, `Virtual Safety Car`, atau bendera kuning (`TrackStatus != "1"`).
- Membuang outlier ekstrim (lap time $> 107\%$ dari median pembalap pada *stint* tersebut).

### 3.3 Empat Pilar Pemodelan Statistik & Simulasi

#### Pilar 1 — Fuel-Corrected Tire Degradation Model
Pada balapan F1, bahan bakar berkurang linear dari start ($\approx 105\text{–}110\text{ kg}$) menuju finis ($\approx 0\text{ kg}$), di mana setiap pengurangan bahan bakar membuat mobil lebih cepat sekitar $\alpha_{\text{fuel}} \approx 0{,}032\text{–}0{,}035\text{ detik/lap}$ (tergantung panjang sirkuit).

1. **Koreksi Bahan Bakar:**
   $$t_{\text{corr}}(l) = t_{\text{raw}}(l) + \alpha_{\text{fuel}} \cdot (l - 1)$$
2. **Normalisasi Base Pace Pembalap:** Menghitung *delta lap time* relatif terhadap *baseline pace* awal *stint* masing-masing pembalap agar perbandingan degradasi antar mobil (cepat vs papan tengah) tetap adil.
3. **Regresi Degradasi Non-Linear (Per Sirkuit & Kompon):**
   $$\Delta t_{\text{deg}}(a, c) = \beta_{1,c} \cdot a + \beta_{2,c} \cdot \max(0, a - a_{\text{cliff},c})^2$$
   di mana $a$ adalah umur ban (*tyre age* dalam lap), $c \in \{\text{SOFT, MEDIUM, HARD}\}$, dan $a_{\text{cliff},c}$ adalah titik awal *tire cliff* (keausan ban mulai menukik tajam), diestimasi dengan *Piecewise Polynomial / Ridge Regression* atau *Gradient Boosting* dengan konstrain monotonik.

#### Pilar 2 — Circuit Pit-Loss & Dirty-Air Traffic Model
- **Pit Loss ($\Delta t_{\text{pit}}$):** Dihitung langsung dari selisih empiris `(in_lap + out_lap) - 2 * normal_pace` seluruh pembalap di sirkuit tersebut (disediakan nilai *Green Flag* dan estimasi *Safety Car* $\approx 0{,}55 \times \Delta t_{\text{pit}}$).
- **Dirty Air / Traffic Penalty:** Jika saat keluar pit (atau selama simulasi) mobil berada pada jarak waktu $g < 1{,}2\text{ detik}$ di belakang mobil yang lebih lambat dan selisih *pace* tidak cukup untuk menyalip (berdasarkan indeks *overtaking difficulty* sirkuit, misal Hungaroring lebih sulit dari Bahrain), kecepatan mobil tertahan mendekati kecepatan mobil di depannya ditambah penalti *dirty air* ($\approx +0{,}35\text{ detik/lap}$).

#### Pilar 3 — Counterfactual Ghost-Car Race Engine
Mesin simulasi menghitung lintasan waktu kumulatif $T_{\text{sim}}(l)$ untuk mobil fokus berdasarkan strategi pilihan pengguna (`pit_lap`, `next_compound`, `safety_car_lap`, `rival_reaction`), lalu membandingkannya *lap-by-lap* terhadap lintasan aktual seluruh 19 mobil lainnya di balapan tersebut:
- Menghasilkan posisi *re-entry* persis setelah keluar pit (misal: keluar di **P8**, $+0{,}7\text{ detik}$ di belakang Alonso → bendera **TRAFFIC TRAP**).
- Memungkinkan perbandingan langsung secara visual antara **Actual Car** (strategi asli balapan) vs **Simulated Ghost Car** (strategi pengguna).

#### Pilar 4 — Monte Carlo Uncertainty Simulation ($N = 500\text{–}1000$)
Keputusan dunia nyata mengandung ketidakpastian. Setiap perubahan parameter pengguna menjalankan simulasi Monte Carlo cepat di klien:
- Variansi *lap time* pembalap: $\epsilon_{\text{lap}} \sim \mathcal{N}(0, \sigma_{\text{driver}}^2)$ (diukur dari residu model pembalap tersebut).
- Variansi durasi eksekusi *pit crew*: $\epsilon_{\text{pit}} \sim \mathcal{N}(0, 0{,}45^2\text{ detik})$ dengan peluang kecil *slow pit stop* ($3\%$ kemungkinan $+2{,}5\text{ detik}$).
- **Output Probabilistik:**
  - **Undercut Success Probability (%)** (peluang berada di depan rival target setelah kedua mobil menyelesaikan pit).
  - **Expected Position Delta ($\mathbb{E}[\Delta P]$)** dan rentang kepercayaan P10–P90.
  - **Traffic Risk Index (0–100%)**.

### 3.4 Validasi Model (Bukti Ketajaman Analitik untuk Juri)
Pipeline Python menghasilkan file laporan validasi (`validation_metrics.json`) yang ditampilkan langsung di tab **Model & Validation**:
1. **Lap-Time Prediction Accuracy:** `RMSE` (detik), `MAE` (detik), dan $R^2$ menggunakan *out-of-sample split* (berdasarkan *stint* / *cross-validation*) per sirkuit & kompon.
2. **Historical Undercut Backtest:** Mengambil seluruh kejadian *undercut attempt* nyata pada 4 balapan dataset (saat mobil belakang masuk pit 1–3 lap sebelum mobil di depannya) lalu menguji seberapa akurat model memprediksi apakah *undercut* tersebut **Berhasil** atau **Gagal**.

### 3.5 Matriks Parameter Model & Pengujian (*Empirical* vs *What-If*)
Agar simulasi tetap **100% berbasis data nyata (ilmiah)** sekaligus fleksibel untuk uji sensitivitas (*counterfactual*), seluruh parameter dikelompokkan menjadi **5 kategori**:

| Kategori | Parameter | Sumber / Nilai Default | Peran di Simulator & Animasi |
| :--- | :--- | :--- | :--- |
| **1. Lintasan & Lingkungan** | Geometri lintasan & profil kecepatan (`X, Y, Speed(s)`) | Empiris (`FastF1` lap tercepat) | Menggambar peta sirkuit GPS asli + kecepatan realistis di tikungan/lurusan |
| | Total lap & panjang sirkuit | Empiris (`FastF1`) | Batas durasi simulasi & proyeksi jarak stint |
| | Circuit Pit Lane Loss ($\Delta t_{\text{pit}}$) | Empiris (Green Flag ~19–25s; SC ~55%) | Penalti waktu saat masuk/keluar *pit lane* |
| | Track Temperature (°C) & Overtaking Difficulty | Empiris (`FastF1` weather + indeks sirkuit) | Memengaruhi tingkat degradasi & batas selisih *pace* untuk menyalip |
| | Dirty Air / Traffic Penalty | Empiris (+0,35–0,50s/lap saat gap $< 1,2\text{s}$) | Memperlambat mobil & memicu radar peringatan *Traffic Trap* |
| **2. Spek Mobil & Tim** | Car Base Pace ($\Delta t_{\text{car}}$) | Empiris (*clean-air pace* tim vs grid) | Menentukan kecepatan dasar mobil di simulasi |
| | Car Tire-Wear Factor ($w_{\text{car}}$) | Empiris (rasio kemiringan degradasi tim) | Menangkap karakter sasis "irit ban" vs "boros ban" |
| | Fuel Burn Effect ($\alpha_{\text{fuel}}$) | Fisika empiris ($\approx -0,032\text{–}0,035\text{ s/lap}$) | Mengoreksi bias penurunan bobot bensin tiap lap |
| | Pit Crew Execution Speed | Empiris rata-rata tim (~2,3–3,2s) | Durasi berhenti di *pit box* + distribusi risiko *slow pit* |
| **3. Pembalap** | Driver Pace Delta & Consistency ($\sigma_{\text{driver}}$) | Empiris (residu lap time di *clean air*) | Kecepatan pembalap & lebar ketidakpastian Monte Carlo |
| | Driver Tire Management Skill | Empiris (degradasi pembalap vs rekan setim) | Menggeser laju keausan ban & ketahanan menjelang *tire cliff* |
| | Posisi Aktual & Riwayat Stint | Empiris (data *lap-by-lap* balapan) | Titik awal simulasi & posisi pembanding (*Actual Car*) |
| **4. Fisika Ban** | Compound (`SOFT`, `MEDIUM`, `HARD`) | Empiris per sirkuit | *Initial grip offset* (Soft tercepat di awal, Hard paling awet) |
| | Linear Degradation ($\beta_1$) & Cliff ($\beta_2, a_{\text{cliff}}$) | Model regresi *piecewise* per sirkuit | Kurva penurunan *pace* dan titik lonjakan keausan ekstrem |
| | Tyre Age (Umur Ban) | Empiris (termasuk *fresh* vs *used*) | Input langsung ke fungsi degradasi $\Delta t_{\text{deg}}(a, c)$ |
| **5. Parameter Uji Interaktif (*What-If UI*)** | **Kontrol Utama:** Grand Prix, Driver, Rival, Target Pit Lap, Next Compound, Rival Reaction, Safety Car Lap | Dipilih / digeser langsung pengguna | Menjalankan ulang *counterfactual race* & Monte Carlo secara *real-time* |
| | **Advanced What-If Lab (Uji Sensitivitas):** Car Pace Upgrade Offset (`-0.5s` s/d `+0.5s/lap`), Tire Wear / Track Temp Multiplier (`0.7x` s/d `1.4x`), Pit Stop Execution Time (`2.0s` s/d `6.0s`) | Default = nilai empiris (`0.0s`, `1.0x`, `~2.4s`), bisa di-*override* + tombol *Reset* | Menguji skenario ekstrem: *upgrade* spek mobil, aspal lebih panas, atau kesalahan kru *pit stop* lambat |

---

## 4. Fitur Produk (Prioritas MVP untuk 3,5 Hari)

### 4.1 P0 — Wajib Selesai (Core MVP)
1. **Curated Race & Scenario Presets (1-Klik "Aha! Moment"):**
   - Pilihan 4 Grand Prix + 3 tombol skenario preset langsung (*"Bahrain Undercut Masterclass"*, *"Hungary Traffic Trap"*, *"Monza Pit-Window Gamble"*) agar juri bisa langsung melihat nilai produk dalam 10 detik.
2. **Interactive Pit-Wall Control Panel & Advanced What-If Lab:**
   - **Kontrol Utama:** Pilih pembalap fokus & rival target, *slider* **Target Pit Lap** (dengan pita warna *Optimal Window* vs *Traffic Zone*), pemilih **Next Tire Compound** (`SOFT` / `MEDIUM` / `HARD`), toggle **Rival Covers Next Lap**, toggle **Safety Car / VSC**, serta tombol **Find Optimal Strategy**.
   - **Advanced What-If Lab (Collapsible Sensitivity Panel):** Memungkinkan pengguna menguji variasi parameter teknis secara *live* di atas baseline empiris—**Car Pace Upgrade Offset** (`-0.5s` s/d `+0.5s/lap`), **Tire Wear / Track Temp Multiplier** (`0.7x` s/d `1.4x`), dan **Pit Crew Stop Time** (`2.0s` s/d `6.0s`)—lengkap dengan indikator `EMPIRICAL` dan tombol `Reset to FIA Baseline`.
3. **Live Animated 2D F1 Circuit & Ghost Car Simulation (Hero Feature!):**
   - Peta sirkuit GPS presisi dari `FastF1`, lengkap dengan jalur *Pit Lane*, garis *Start/Finish*, dan zona DRS.
   - **Animasi 60 FPS** mobil F1 berbentuk siluet top-down yang berotasi mengikuti tangen lintasan dan kecepatannya berubah realistis (melambat di tikungan tajam, melesat di lintasan lurus).
   - Menampilkan **semua mobil aktif**, mobil **Actual** (strategi asli), dan **Simulated Ghost Car** (berpendar Cyan) yang masuk/keluar *pit lane* sesuai lap pilihan pengguna.
   - Efek visual *Pit Stop Box Progress*, garis penghubung *Delta Gap* antara Actual vs Ghost, dan radar merah *Dirty Air Warning* saat terjebak *traffic*.
   - Kontrol pemutar: Play/Pause, Scrubber Lap, Kecepatan (`1x`, `2x`, `5x`, `10x`), dan tombol **`Jump to Pit Window`** (langsung loncat 2 lap sebelum momen pit stop!).
4. **Actionable Race Engineer Brief (Bahasa Non-Teknis):**
   - Kartu keputusan otomatis di atas panel kontrol dengan status tegas:
     - `BOX THIS LAP — UNDERCUT VIABLE` (Hijau)
     - `STAY OUT — TRAFFIC TRAP DETECTED` (Merah/Oranye)
     - `MARGINAL — HOLD POSITION` (Kuning)
   - Disertai 3 poin penjelasan berbahasa manusia (misal: *"Masuk di Lap 18 memberi udara bersih dengan gap +2,4s di depan Ocon; bertahan hingga Lap 22 membuat ban Soft melewati titik cliff (+0,48s/lap)."*).
5. **Interactive Telemetry & Monte Carlo Charts:**
   - **Tire Degradation Curve:** Data asli vs garis kurva model + tanda zona *Tire Cliff*.
   - **Gap-to-Rival Race Trace:** Perbandingan selisih waktu ke rival (Strategi Asli vs Simulasi).
   - **Monte Carlo Position Distribution:** Grafik probabilitas posisi finis.
6. **Model Transparency & Validation Tab:**
   - Menampilkan metrik akurasi (`MAE`, `RMSE`, `Backtest Accuracy`), penjelasan singkat koreksi bahan bakar & metodologi, serta tabel ringkasan koefisien degradasi per sirkuit.

### 4.2 P1 — Stretch Goals (Dikerjakan Jika P0 Tuntas Sebelum Hari ke-3)
- **Strategy Optimization Matrix (Heatmap):** Matriks 2D (Lap Pit vs Kompon Ban) menampilkan perkiraan perubahan waktu total/posisi.
- **2-Stop vs 1-Stop Comparator:** Membandingkan strategi 1 kali pit vs 2 kali pit secara berdampingan.
- **Export Strategy Report (PNG/Summary Copy):** Tombol salin ringkasan strategi ala *Post-Race Debrief*.

---

## 5. Rekomendasi Tech Stack & Struktur Repository

Agar **animasi mobil F1 60 FPS super mulus**, kode **Python analytics tetap 100% open-source & reproducible**, serta bisa **di-deploy gratis tanpa server lambat**:

| Layer | Teknologi | Alasan Pemilihan |
| :--- | :--- | :--- |
| **Data & ML Pipeline** | Python 3.11+, `fastf1`, `pandas`, `numpy`, `scikit-learn`, `scipy` | Standar emas *sports analytics*; kuat di sisi *Analytical Insight* & validasi ilmiah. |
| **Frontend Web App** | `Vite` + `React` + `TypeScript` + `Tailwind CSS` | Build super cepat, zero-lag UI, cocok untuk *interactive simulator*. |
| **F1 Track Animation Engine** | **HTML5 Canvas 2D API** (`requestAnimationFrame`) | Ringan, tajam (Retina DPR scaling), sanggup menggambar 20 mobil F1 + *Ghost Car* + efek glow & rotasi halus di 60 FPS. |
| **Charts & Telemetry** | `Recharts` (atau `Chart.js` / `ECharts`) | Bersih, responsif, tooltip interaktif untuk grafik degradasi, *race trace*, dan Monte Carlo. |
| **Deployment** | **Vercel** atau **GitHub Pages** | Gratis, deploy otomatis dari GitHub, *uptime* 100% saat juri menilai. |

### Struktur Folder Repository
```text
apexwall/
├── README.md                     # Dokumentasi lengkap, GIF demo, cara jalankan & hasil validasi
├── PRD.md                        # Dokumen spesifikasi produk ini
├── UI.md                         # Spesifikasi desain visual & animasi 60 FPS
├── pipeline/                     # Python Data Science & Validation Pipeline
│   ├── requirements.txt
│   ├── 01_fetch_races.py         # Unduh & cache 4 balapan dari FastF1
│   ├── 02_train_models.py        # Fuel-correction, Tire Degradation, Pit Loss & Traffic models
│   ├── 03_validate_backtest.py   # Out-of-sample RMSE/MAE + Historical Undercut Backtest
│   ├── 04_export_web_json.py     # Ekspor track geometry (X,Y,Speed) + race data + models ke JSON
│   └── outputs/                  # Laporan validasi & grafik notebook/evaluasi
└── web/                          # Aplikasi Web Pit Wall Interaktif (React + TS + Canvas)
    ├── public/data/              # JSON hasil pipeline (siap muat instan)
    └── src/
        ├── engine/               # Physics/Undercut Simulator + Monte Carlo + Canvas 60fps Renderer
        ├── components/           # TrackCanvas, StrategyControls, EngineerBrief, TimingTower, Charts
        └── pages/                # PitWallView, ValidationView
```

---

## 6. Rencana Eksekusi Sprint 3,5 Hari (1 Jan – 5 Jan 2027)

| Jadwal | Fokus Utama | Deliverable Konkret |
| :--- | :--- | :--- |
| **Hari 0 (1 Jan Malam)** | Setup & Validasi Lingkungan | Cek Python/Node.js, init repo GitHub, tarik 1 balapan tes via `FastF1` (Bahrain) untuk memastikan struktur data & koordinat GPS trek bersih. |
| **Hari 1 (2 Jan)** | **Data & ML Pipeline (Python)** | Selesaikan `01_fetch_races.py` (4 balapan), `02_train_models.py` (fuel-corrected degradation + pit loss), `03_validate_backtest.py` (RMSE/MAE + undercut backtest), dan ekspor JSON ke `/web/public/data/`. |
| **Hari 2 (3 Jan)** | **Simulation Engine + Animasi Mobil F1 60 FPS** | Bangun React app, `simulationEngine.ts` (counterfactual + traffic + Monte Carlo), dan **HTML5 Canvas F1 Circuit Animator** (sirkuit GPS asli, 20 mobil + Ghost Car Cyan, animasi pit lane, playback HUD). |
| **Hari 3 (4 Jan)** | **Pit Wall UI Polish & Analytics Charts** | Selesaikan Timing Tower, Actionable Race Engineer Brief, 3 grafik telemetri, Tab Validasi Model, tombol Preset Skenario, dan *responsive polish*. |
| **Hari 4 (5 Jan Pagi – 13:00 WIB)** | **Deploy, Dokumentasi & Submit Devpost** | Deploy ke Vercel/GitHub Pages, rekam GIF/screenshot untuk README & Devpost, tulis deskripsi proyek yang kuat & jelas bagi juri non-teknis, uji coba ulang seluruh link, lalu **submit minimal 2 jam sebelum tenggat (15:00 WIB)**. |

---

## 7. Checklist Wajib Submission Devpost
- [ ] Repositori **GitHub Publik** dengan kode Python pipeline + Web app yang bersih dan terdokumentasi (`README.md`).
- [ ] **Live Prototype URL** yang langsung bisa dibuka dan dimainkan juri tanpa perlu login atau instalasi lokal.
- [ ] **Deskripsi Devpost** terstruktur: *Inspiration (Masalah Nyata)* → *What It Does* → *Analytical Methodology & Validation Metrics* → *Actionable Impact for Race Teams*.
- [ ] Screenshot & GIF animasi simulasi mobil F1 (opsional video demo singkat 90 detik sebagai nilai tambah besar).
