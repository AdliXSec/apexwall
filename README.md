# ApexWall — F1 Pit-Window & Undercut Strategy Simulator

> **AQX Sports Analytics Data Bowl 5.0** — Open-Source Motorsport Strategy & Telemetry Platform

**ApexWall** mengubah data telemetri resmi FIA (**OpenF1 API v1**, 100% gratis tanpa login) menjadi **Pit Wall Decision Engine** interaktif dengan animasi mobil F1 60 FPS di sirkuit GPS asli, model degradasi ban terkoreksi bahan bakar (*Fuel-Corrected Tire Degradation*), deteksi jebakan *traffic / dirty air*, serta simulasi ketidakpastian **Monte Carlo**.

---

## Arsitektur Hybrid (Cloud Colab Training + Ultra-Fast Local Web App)

Karena pengunduhan telemetri `FastF1` dan pelatihan model membutuhkan RAM & bandwidth besar, pipeline analitik dijalankan di **Google Colab** (gratis), lalu hasilnya berupa bundle JSON ringan dijalankan secara instan di browser:

```text
[Google Colab GPU: ApexWall_F1_Pipeline_Colab.ipynb]
        │  1. Fetch 20 Dry FIA GP races 2023-2024 (OpenF1 API v1, zero-auth!)
        │  2. 6-Model Benchmark (XGBoost CUDA + LightGBM + PyTorch Uncertainty ResNet) + SHAP
        │  3. Historical Undercut ML Classifier & Backtest (20 Races)
        ▼
[apexwall_data_bundle.zip]  ──► ekstrak ke ──►  web/public/data/*.json
                                                        │
                                                        ▼
                                  [React + TypeScript + HTML5 Canvas 60 FPS]
```

---

## Cara Menjalankan Pipeline Pelatihan Model di Google Colab

1. Buka [Google Colab](https://colab.research.google.com/).
2. Pilih **File → Upload notebook**, lalu unggah file:
   `pipeline/ApexWall_F1_Pipeline_Colab.ipynb`
3. Klik **Runtime → Run all** (estimasi ~2–4 menit; seluruh komputasi berjalan di server Google Colab, bukan di laptop).
4. Setelah selesai, Colab akan menampilkan grafik peta sirkuit + kurva degradasi + metrik validasi (`MAE`, `RMSE`, `Undercut Backtest Accuracy`), lalu otomatis mengunduh **`apexwall_data_bundle.zip`**.
5. Ekstrak seluruh file `.json` dari ZIP tersebut ke folder:
   `web/public/data/`

---

## Cara Menjalankan Aplikasi Web Pit Wall Secara Lokal

```bash
cd web
npm install
npm run dev
```

Buka browser ke URL lokal yang ditampilkan Vite (biasanya `http://localhost:5173`).

---

## Dokumentasi Proyek
- [PRD.md](./PRD.md) — Spesifikasi produk, 4 pilar model statistik/ML, matriks parameter uji, dan rencana sprint.
- [UI.md](./UI.md) — Spesifikasi desain *Dark Carbon Pit Wall*, layout, dan arsitektur animasi mobil F1 60 FPS.
"# apexwall" 
