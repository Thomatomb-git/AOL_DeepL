# Project Plan — 2D Wind & Obstacle Basketball Deep Reinforcement Learning

**Mata Kuliah:** COMP6826001 — Deep Learning (Final Project / AOL)  
**Repository:** `AOL_DeepL` (https://github.com/Thomatomb-git/AOL_DeepL)  
**Deliverables Utama (sesuai `soal.pdf`):**
1. **Working Deep Learning Application/System** (Web-based Interactive 2D Basketball Game + Live DRL Agent)
2. **Technical Report** (lengkap 10 bab sesuai struktur Section 18 `soal.pdf`, termasuk AI Usage Log)

---

## 1. Real-World Problem Framing (Kunci Nilai LO-4 — 15%)

Karena rubrik `soal.pdf` menekankan bahwa proyek harus menyelesaikan **real-world problem** (bukan sekadar demo game), berikut framing akademis yang kuat untuk proyek ini:

- **Problem Domain:** *Adaptive Ballistic Trajectory Control under Stochastic Environmental Disturbances & Non-Linear Obstacles*.
- **Who has the problem (Target User / Stakeholder):**
  1. **Game Developers & Physics-Engine Designers:** Kesulitan merancang AI/NPC untuk game berbasis fisika proyektil (*slingshot/artillery/sports games*) yang adaptif terhadap variabel lingkungan dinamis (angin, kontur medan acak, rintangan pantul) tanpa harus menulis rumus analitik yang rapuh setiap kali mekanik baru ditambahkan.
  2. **Robotics & Control Learners / Educators:** Membutuhkan sandbox visual untuk memahami bagaimana *Deep Reinforcement Learning* (DRL) menyelesaikan kontrol kontinu (*continuous control*) ketika solusi fisika *closed-form* tidak lagi mudah dihitung (misalnya saat jalur langsung terhalang obstacle sehingga butuh lintasan melambung tinggi atau *bank-shot* memantul).
- **Why Deep Learning (DRL) is Appropriate:**
  - Jika hanya ada gravitasi, sudut dan tenaga tembakan bisa dihitung dengan rumus parabola standar.
  - Namun dengan kombinasi **vektor angin 2D**, **elevasi terrain acak**, dan **rintangan awan yang memantulkan bola secara elastis** (serta papan/rim basket), ruang solusi menjadi **non-linear dan diskontinu** (sedikit perubahan sudut bisa membuat bola terpantul awan ke arah berlawanan).
  - **Deep Reinforcement Learning (Continuous Control)** mampu mempelajari *policy* pemetaan dari kondisi lingkungan (state) ke aksi kontinu `[angle, power]` langsung dari interaksi simulasi tanpa perlu menurunkan persamaan analitik untuk setiap konfigurasi obstacle.
- **Usage Scenario:**
  - Web app interaktif digunakan sebagai *interactive AI sandbox* (mode Human vs AI, pengujian skenario ekstrem, dan perbandingan langsung antar model hasil eksperimen).

---

## 2. Desain Game & Physics Engine 2D

Agar simulasi realistis, cepat dilatih, dan enak dilihat saat presentasi:

### 2.1 Dunia Simulasi (Coordinate System)
- **Ukuran Arena:** `800 x 500` unit (skala 1:1 atau responsif di HTML5 Canvas).
- **Gravitasi:** Konstanta $g$ ke bawah (misalnya `g = 500 px/s²`).
- **Time-step Fisika ($\Delta t$):** Fixed time-step (misalnya `dt = 1/60 s`, maksimal 5–6 detik per tembakan agar tidak *infinite loop*).

### 2.2 Elemen Utama
1. **Random Terrain (Kontur Daratan Acak):**
   - Daratan direpresentasikan sebagai kurva/poligon halus (misalnya kombinasi gelombang sinus / piecewise linear heightmap) dengan 3+ pola variasi:
     - *Flat* (datar)
     - *Hill-to-Valley* (bola di puncak bukit, ring di lembah)
     - *Valley-to-Hill* (bola di lembah, ring di puncak bukit)
     - *Random Undulating* (bukit-lembah acak)
   - Posisi start bola `(x_ball, y_ball)` berada di sisi kiri di atas permukaan terrain; posisi ring `(x_hoop, y_hoop)` berada di sisi kanan di atas tiang dari permukaan terrain.
2. **Slingshot Mechanics (Aksi Pemain / Agent):**
   - Pemain menarik panah dari bola ke belakang untuk menentukan:
     - **Launch Angle ($\theta$):** misal `10°` hingga `85°`
     - **Launch Power ($P$):** misal `20%` hingga `100%` (dipetakan ke kecepatan awal $v_0$)
   - Di Web UI, player bisa *click-and-drag* dengan indikator garis arah + kekuatan (tanpa *cheat full trajectory* agar menantang, atau bisa ada toggle bantuan).
3. **Wind (Angin Horizontal):**
   - Bekerja **hanya secara horizontal** ($w_x$, bertiup ke kiri/headwind atau ke kanan/tailwind) dengan rentang tertentu (misal `[-150, +150] px/s²`).
   - Bekerja sebagai percepatan horizontal tambahan pada bola selama di udara:
     $$a_x = w_x, \quad a_y = g$$
   - Ditampilkan di UI dengan indikator panah angin kiri/kanan + nilai kecepatan + partikel angin bergerak agar mudah dipahami audiens saat presentasi.
4. **Cloud Obstacles (Rintangan Awan Pantul — Statis):**
   - Jumlah awan: **0 hingga 3 buah** (posisi acak per episode, **tetap/diam** selama ronde berlangsung).
   - Bentuk fisika: *Axis-Aligned Bounding Box (AABB)* dengan sudut membulat atau gabungan lingkaran (secara visual digambar seperti awan solid/bouncy cloud).
   - **Aturan Pantulan:** Jika bola menyentuh awan, kecepatan bola dipantulkan terhadap normal permukaan dengan koefisien restitusi $e \approx 0.75$ (sedikit kehilangan energi).
   - **Constraint Spawn (Penting!):** Awan tidak boleh muncul menimpa posisi start bola atau tepat menutup mulut ring (harus ada *safe radius* di sekitar bola dan ring agar level selalu mungkin diselesaikan).
5. **Ring Basket (Hoop & Backboard):**
   - Memiliki **rim kiri**, **rim kanan** (titik collision melingkar agar bola bisa memantul di bibir ring!), **backboard** di sisi kanan ring (memungkinkan *bank shot*!), dan **sensor skor** di tengah ring (bola dihitung masuk jika melewati garis tengah ring dari **atas ke bawah**).

---

## 3. Formulasi Deep Reinforcement Learning (LO-1 & LO-2)

### 3.1 Mengapa Single-Shot Continuous Control (1-Step MDP)?
Pada game slingshot, keputusan hanya diambil **1 kali per tembakan** (setelah bola dilepas, fisika berjalan deterministik sampai bola masuk ring / menyentuh tanah / keluar layar).
- Formulasi ini adalah **1-Step Continuous-Action MDP (Contextual Bandit dengan Deep RL)**:
  - Agent melihat `state` $s$ → memilih aksi kontinu $a = [\theta, P]$ → simulator menjalankan fisika penuh → mengembalikan `reward` $r$ dan `done = True`.
- **Keuntungan besar:**
  - Training sangat cepat dan stabil (puluhan hingga ratusan ribu episode bisa dilatih dalam hitungan menit di CPU/GPU standar).
  - Tetap menggunakan arsitektur Deep RL modern (PyTorch Actor-Critic: **PPO, SAC, TD3**) dan *continuous action space*.
  - *Catatan:* Untuk *gamma* ($\gamma$), pada 1-step MDP nilai return langsung sama dengan reward ($G_t = r_t$), sehingga *critic* belajar memprediksi expected reward $Q(s, a)$ secara sangat akurat!

### 3.2 Observation / State Space (Input Neural Network)
Semua fitur dinormalisasi ke rentang `[-1, 1]` atau `[0, 1]` (**Data Preparation — LO-1**):
- **Relatif posisi target:** $\Delta x = x_{\text{hoop}} - x_{\text{ball}}$, $\Delta y = y_{\text{hoop}} - y_{\text{ball}}$
- **Posisi absolut bola & ring:** $(x_{\text{ball}}, y_{\text{ball}}, x_{\text{hoop}}, y_{\text{hoop}})$ (dinormalisasi terhadap ukuran arena)
- **Angin Horizontal:** $w_x$ (dinormalisasi ke `[-1, 1]` terhadap batas maks angin)
- **Fitur Terrain:** Tinggi terrain pada $K$ titik sampel (misal $K = 8$ titik merata antara bola dan ring) agar agent tahu apakah ada bukit tinggi yang menghalangi tembakan rendah.
- **Fitur Obstacle Awan (Fixed-Size Slot Encoding):**
  - Karena jumlah awan variabel (0–3), gunakan **3 slot tetap** (masing-masing: `active_flag (0/1)`, `cx_rel`, `cy_rel`, `width`, `height`) = `3 × 5 = 15` fitur. Slot kosong diisi `0`.
  - Diurutkan berdasarkan jarak horizontal dari bola agar representasi konsisten (*permutation consistency*).
- **Total dimensi state:** ~28 fitur numerik terstruktur → sangat cocok untuk arsitektur **MLP (Multi-Layer Perceptron)** di PyTorch.

### 3.3 Action Space (Output Neural Network)
- **Continuous 2D Action** $a \in [-1, 1]^2$:
  - $a_0 \rightarrow$ sudut tembak $\theta \in [10^\circ, 85^\circ]$
  - $a_1 \rightarrow$ kekuatan tembak $P \in [P_{\min}, P_{\max}]$

### 3.4 Reward Function Design (Sangat Penting untuk Eksperimen!)
1. **Sparse Reward (untuk Baseline):**
   - `+10.0` jika masuk ring, `0.0` jika gagal.
   - *(Hipotesis: agent akan sangat lambat atau gagal konvergen karena jarang sekali menembak masuk secara acak).*
2. **Dense Shaped Reward (untuk Eksperimen Utama):**
   - **Proximity Reward:** Berdasarkan jarak terdekat (*minimum Euclidean distance*) $d_{\min}$ antara lintasan bola dengan pusat ring:
     $$r_{\text{dist}} = 2.0 \cdot \exp\left(-\frac{d_{\min}}{\sigma}\right)$$
   - **Score Bonus:** `+10.0` jika bola masuk ring dari atas.
   - **Swish / Clean Shot Bonus:** `+1.5` jika masuk tanpa menyentuh rim/awan (opsional, mendorong tembakan bersih).
   - **Obstacle Penalty (Ringan):** `-0.3` jika menabrak awan dan gagal masuk (tapi **tidak** dihukum jika pantulan awan justru membuat bola masuk ring — memungkinkan AI menemukan *trick shot*!).

### 3.5 Dataset & Evaluation Split (Memenuhi Rubrik "Data Preparation" — LO-1)
Dalam RL, "dataset" adalah distribusi skenario environment + pengalaman interaksi (*rollout/replay buffer*). Agar evaluasi objektif, ilmiah, dan *reproducible* (setara Train / Val / Test split):
- **Training Distribution:** Procedural random seeds (tanpa batas, dihasilkan on-the-fly saat training).
- **Validation Set (Fixed 200 Levels):** 200 konfigurasi level tetap (`val_levels.json`) untuk memantau kurva validasi selama training, memilih checkpoint terbaik, dan tuning hyperparameter.
- **Test Set (Fixed 500 Levels):** 500 konfigurasi level baru (`test_levels.json`) yang tidak pernah dilihat selama training, dibagi ke dalam beberapa kategori tingkat kesulitan:
  - *Easy* (tanpa angin, tanpa awan, terrain datar)
  - *Medium* (+ angin & terrain acak)
  - *Hard* (+ 1–3 awan obstacle, angin, terrain acak)
- **Out-of-Distribution / Stress Test Set (100 Levels):** Angin 1.5× lebih kencang dari range training, atau 4 awan — khusus untuk analisis **Robustness & Limitations (LO-4)**.

---

## 4. Rencana Eksperimen Terstruktur — 2 Model: PPO vs SAC (LO-1, LO-2, LO-3)

Kita fokus menggunakan **2 algoritma Deep RL berbasis PyTorch (Stable-Baselines3)** yaitu **PPO** (*on-policy*) dan **SAC** (*off-policy*). Dua model ini sudah sangat kuat untuk kontras teoritis & praktis, sambil tetap memenuhi syarat minimal 1 Baseline + ≥ 2 skenario eksperimen di `soal.pdf`:

| ID | Model / Algoritma | Variabel yang Diubah | Tujuan / Pertanyaan Riset |
|---|---|---|---|
| **Baseline** | **PPO** | Sparse Reward (`+10` masuk, `0` gagal), MLP `[64, 64]`, Full Random Env | Titik pembanding awal. Menguji apakah RL bisa belajar tanpa reward shaping. |
| **E1** | **PPO** | **Reward Shaping:** Sparse → Dense Shaped Reward | Mengukur dampak *dense proximity reward* terhadap kecepatan konvergensi dan success rate. |
| **E2** | **SAC** | **Algoritma:** On-policy (PPO) → Off-policy (SAC) pada Dense Reward | Membandingkan *sample efficiency*, stabilitas, & akurasi antara PPO vs SAC pada continuous control. |
| **E3** | **SAC** (atau Best Model) | **Curriculum Learning:** Bertahap (Easy → Medium → Hard) vs Direct Hard | Menguji apakah belajar bertahap meningkatkan performa pada skenario awan & bukit kompleks. |
| **E4** | **SAC** (atau Best Model) | **Kapasitas Network:** MLP `[64, 64]` vs `[256, 256]` | Menganalisis *trade-off* kapasitas model, ukuran file, training time, dan *inference time*. |

*(Opsional tambahan yang sangat kuat untuk pembanding: **Supervised / Heuristic Baseline** atau **Random Agent** sebagai batas bawah).*

### Metrik Evaluasi & Analisis yang Akan Dilaporkan
- **Performance Metrics:**
  - `Success Rate (%)` (overall & per tingkat kesulitan: Easy / Medium / Hard)
  - `Mean Episode Reward`
  - `Mean Minimum Distance to Hoop (px)`
  - `Swish Rate (%)` & `Trick-Shot / Cloud-Bounce Score Rate (%)`
- **Training Analysis (LO-3):**
  - Grafik *Training Reward* & *Validation Success Rate* vs *Timesteps*
  - *Policy Loss*, *Value/Critic Loss*, *Entropy* (untuk mendeteksi *underfitting*, *overfitting*, *premature convergence*, atau *unstable training*)
- **Error Analysis (Section 14):**
  - Kategorisasi kegagalan pada Test Set (misal: *Blocked by Cloud*, *Headwind Under-power*, *Steep Hill Collision*, *Rim Bounce-out*) lengkap dengan contoh visual lintasan yang gagal.
- **Computational Cost (Section 15):**
  - Training time (menit), jumlah parameter, ukuran file model (KB/MB), dan *inference time* per tembakan (ms).

---

## 5. Flow End-to-End: Training → Evaluasi → Web Presentation

```text
[1. TRAINING (Offline, Python Headless — Tanpa Browser)]
    env/physics.py + basketball_env.py  <──▶  PPO / SAC (PyTorch)
            │  (ribuan simulasi/detik)
            ▼
    Simpan checkpoint model terlatih ke folder `models/` (mis. ppo_sparse.zip, ppo_shaped.zip, sac_best.zip)
    Simpan log training & kurva validasi ke folder `results/`

[2. EVALUASI (Offline, Python)]
    Load model dari `models/` ──▶ Uji pada `test_levels.json` (500 level) & `ood_levels.json` (100 level)
            ▼
    Hasilkan tabel perbandingan metrik, grafik, & Error Analysis untuk Technical Report

[3. PRESENTASI / DEMO WEB (Cloud Deployed — Buka URL di PC Kampus)]
    Export Actor MLP PyTorch → ONNX (`models/*.onnx`, verifikasi selisih < 1e-6)
            ▼
    Deploy `FastAPI` + `env/physics.py` + `onnxruntime` via Docker ke **Hugging Face Spaces** (Gratis)
            ▼
    Browser di PC Kampus (cukup buka URL publik, tanpa install Python/uv!)
       │  1) User klik "AI Shoot" (kirim state level + pilihan model)
       ▼
    FastAPI Backend (Cloud)
       │  2) Jalankan model ONNX (hasil export PyTorch) → prediksi `[angle, power]` (< 1 ms)
       │  3) Jalankan `env/physics.py` → hasilkan array lintasan `[(x, y), ...]` + status skor
       ▼
    Browser di PC Kampus (HTML5 Canvas 60 FPS)
       └─ 4) Animasi panah tarikan & bola terbang mengikuti lintasan dengan mulus
```

### Pilihan Arsitektur Web & Deployment: **FastAPI + ONNX Runtime (Export dari PyTorch) di Hugging Face Spaces** — *Recommended!*
- **Kenapa Export PyTorch → ONNX untuk Backend Cloud?**
  - Training tetap 100% menggunakan **PyTorch (Stable-Baselines3)**.
  - Setelah selesai training, bobot *Actor Network* di-export ke format `.onnx` (ukuran cuma puluhan KB, output identik dengan PyTorch dengan toleransi `< 1e-6`).
  - Container backend hanya perlu `fastapi`, `uvicorn`, `numpy`, dan `onnxruntime` (ringan, RAM < 100 MB, build cepat, inference < 1 ms) sambil tetap menjalankan **`env/physics.py` yang persis sama** (*Zero Physics Mismatch*).
- **Platform Hosting Gratis (Tinggal Buka Link di PC Kampus):**
  - **Utama: Hugging Face Spaces (Docker SDK)** — 100% gratis tanpa kartu kredit, dapat 16 GB RAM & 2 vCPU, didesain khusus untuk demo AI/ML.
  - **Alternatif/Backup: Render.com (Free Tier)** — langsung auto-deploy dari repo GitHub `AOL_DeepL` (aman di limit 512 MB RAM karena sudah pakai ONNX Runtime, bukan PyTorch full).
- **Nilai Plus untuk Laporan (LO-4 *Deployment Considerations*):**
  - Strategi *Train in PyTorch → Export to ONNX for Lightweight Cloud Inference* adalah praktik industri nyata dan sangat kuat untuk dibahas di Bab 8 (*Deployment Considerations* & *Computational Cost*).
- **Kenapa pakai Backend Python?**
  - **Zero Physics Mismatch:** Engine fisika yang dipakai saat training di Python adalah **kode yang persis sama** dengan yang dipakai saat demo di web! Tidak ada risiko bola masuk di Python tapi meleset di JavaScript.
  - **Real PyTorch Inference:** Memenuhi alur wajib `soal.pdf`:  
    `User/Env Input → Preprocessing (Normalization) → Trained PyTorch DRL Model → Inference → Prediction [angle, power] → Physics Simulation → Visual Output`.
  - Sangat mudah dijalankan saat presentasi (cukup jalankan 1 perintah `uvicorn`, lalu buka `http://localhost:8000` di browser).

### Fitur Web UI untuk Demo & Presentasi
1. **Canvas Arena Interaktif (60 FPS):**
   - Visualisasi bukit/lembah, awan obstacle, ring + jaring, partikel angin + kompas arah angin, dan jejak parabola (*trajectory trail*).
2. **3 Mode Permainan:**
   - **Human Mode:** Tarik bola (*slingshot drag*) pakai mouse/touch untuk menembak.
   - **AI Agent Mode:** Klik *"AI Shoot"* atau *"Auto-Play"* untuk melihat agen DRL membidik & menembak secara real-time.
   - **Human vs AI Mode:** Bermain pada level/seed yang sama bergantian untuk membandingkan skor manusia vs AI.
3. **Model Switcher (Killer Feature untuk Presentasi ke Dosen!):**
   - Dropdown untuk mengganti model secara live di web: misalnya *Baseline (PPO Sparse)* vs *PPO Shaped* vs *SAC Best*. Dosen bisa langsung melihat perbedaan nyata kualitas tembakan antar eksperimen!
4. **Interactive Environment Sandbox:**
   - Slider untuk mengatur **Wind X/Y**, **Jumlah Awan (0–3)**, **Terrain Type**, dan tombol **Randomize Level** / **Load Test Level**.
5. **Live AI Telemetry Panel:**
   - Menampilkan aksi prediksi model (`Angle`, `Power`), `Inference Time (ms)`, jarak terdekat ke ring, dan statistik akurasi sesi.

---

## 6. Rencana User Testing / Practical Evaluation (Section 17)

- Setelah web app selesai, lakukan pengujian langsung dengan **5–10 partisipan** (teman kuliah / target user).
- Partisipan diminta mencoba:
  1. Menembak 5–10 ronde di *Human Mode* (merasakan sulitnya angin + awan + terrain).
  2. Menonton & menguji *AI Agent Mode* (termasuk mencoba mengubah angin & awan di Sandbox).
  3. Membandingkan *Baseline Model* vs *Best Model*.
- Kumpulkan feedback kuantitatif (skala Likert 1–5) & kualitatif mengenai: *Usability*, *AI Accuracy/Believability*, *Visual Clarity*, *Latency*, dan *Limitations*.
- Data asli dari pengujian ini dimasukkan ke Bab 8 (*Real-World Evaluation*) di Technical Report.

---

## 7. Rencana Struktur Folder Repository (`AOL_DeepL`)

```text
AOL_DeepL/
├── plan.md                     # Dokumen perencanaan ini
├── README.md                   # Dokumentasi cara install, train, dan run web app
├── Dockerfile                  # Container ringan untuk deploy ke Hugging Face Spaces / Render
├── requirements.txt            # Dependencies training (torch, gymnasium, stable-baselines3, dll.)
├── requirements-web.txt        # Dependencies ringan khusus deploy cloud (fastapi, uvicorn, onnxruntime, numpy)
├── .gitignore                  # Ignore __pycache__, .venv, soal.pdf, logs besar, dll.
├── soal.pdf                    # Soal & rubrik tugas (di-ignore agar tidak ikut ke-push ke repo public)
│
├── env/
│   ├── physics.py              # Pure 2D physics engine (gravity, wind, terrain, cloud bounce, hoop)
│   ├── basketball_env.py       # Gymnasium Environment wrapper (obs, action, reward, level generator)
│   └── benchmarks.py           # Generator & loader fixed val/test/stress levels (JSON)
│
├── training/
│   ├── train.py                # Script training terstruktur (mendukung PPO & SAC, curriculum, dll.)
│   ├── evaluate.py             # Evaluasi model pada Val/Test/OOD sets & export hasil CSV/JSON
│   ├── export_onnx.py          # Export Actor MLP PyTorch → ONNX + verifikasi numerik (< 1e-6)
│   ├── error_analysis.py       # Kategorisasi error & generate plot kurva training/perbandingan
│   └── configs/                # Konfigurasi YAML/JSON untuk Baseline & E1–E4
│
├── models/                     # Checkpoint model terlatih (baseline, e1..e5)
├── results/                    # Grafik (PNG), tabel metrik (CSV/JSON), log training asli
│
├── web/
│   ├── app.py                  # FastAPI server (serve frontend + API inference & physics rollout)
│   └── static/
│       ├── index.html          # Halaman utama web game
│       ├── style.css           # Styling modern & clean
│       └── game.js             # HTML5 Canvas rendering, slingshot input, animasi, telemetry UI
│
└── report/
    └── ai_usage_log.md         # Catatan transparan penggunaan AI & verifikasinya (Section 20)
```

---

## 8. Tahapan Pengerjaan (Roadmap)

- **Fase 1 — Physics Engine & Gymnasium Environment**
  - Bangun `env/physics.py` + unit test (pastikan pantulan awan, deteksi skor ring dari atas, angin, dan terrain akurat).
  - Bangun `env/basketball_env.py` (Gymnasium API) + verifikasi dengan `check_env`.
  - Generate fixed benchmark sets (`val_levels.json`, `test_levels.json`, `ood_levels.json`).
- **Fase 2 — Web Prototype Awal (Visual Verification)**
  - Bangun `web/app.py` dan Canvas UI sederhana agar kita bisa **melihat langsung** dan menguji fisika game secara visual (Human Mode) sebelum melatih RL! *(Sangat penting agar tidak melatih model di fisika yang bug).*
- **Fase 3 — Training & Eksperimen DRL (Baseline + E1–E5)**
  - Latih Baseline (PPO Sparse), E1 (PPO Shaped), E2 (SAC), E3 (TD3), E4 (Curriculum), E5 (Architecture).
  - Simpan semua log training asli, checkpoint, dan metrik evaluasi.
- **Fase 4 — Analisis, Visualisasi & Error Analysis**
  - Buat grafik training curves, tabel perbandingan model, analisis error, dan uji Robustness (OOD).
- **Fase 5 — Integrasi Penuh Web App & Polish**
  - Tambahkan Model Switcher, Human vs AI Mode, Interactive Sandbox, dan Live Telemetry Panel.
- **Fase 6 — User Testing & Technical Report**
  - Lakukan user testing nyata, lengkapi `AI Usage Log`, dan susun Technical Report 10 bab sesuai `soal.pdf`.

---

## 9. AI Usage Log & Integritas Akademik (Section 19–22 `soal.pdf` — 10%)

Setiap kali menggunakan bantuan AI, kita akan mencatatnya di `report/ai_usage_log.md` dengan format:
`AI Tool | Purpose | Project Component | How Output Was Verified`

**Prinsip Wajib:**
- Semua hasil training, metrik, grafik, dan user feedback **harus berasal dari eksperimen & pengujian nyata** (tidak boleh ada angka simulasi/palsu).
- Setiap kode/arsitektur yang dibantu AI harus diverifikasi (unit test fisika, `check_env`, validasi kurva training, dan uji langsung di web app).
