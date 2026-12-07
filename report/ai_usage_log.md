# AI Usage Log & Verification Reflection (Section 10 / 20 — `soal.pdf`)

> **Instruksi:** Tabel ini mencatat penggunaan AI secara transparan selama pengembangan proyek `AOL_DeepL`. Sesuaikan/tambahkan catatan refleksi pribadi kamu sebelum dimasukkan ke Bab 10 Technical Report.

| No | AI Tool | Purpose | Project Component | How Output Was Verified |
|---|---|---|---|---|
| 1 | Antigravity (AI Coding Assistant) | Problem framing, MDP formulation, and structured experimental design aligned with rubric | Project Planning (`plan.md`) | Reviewed against all 10 report sections and grading rubric in `soal.pdf`; adjusted design to 2 algorithms (PPO & SAC), horizontal wind, and static clouds. |
| 2 | Antigravity (AI Coding Assistant) | Implementation of 2D physics engine, Gymnasium wrapper, and benchmark level generator | `env/physics.py`, `env/basketball_env.py`, `env/benchmarks.py` | Verified with 7 automated `pytest` unit tests (analytical parabola swish, wind deflection, cloud bounce, upward-crossing rejection, `gymnasium.utils.env_checker.check_env`) and visual gameplay testing in Human Mode. |
| 3 | Antigravity (AI Coding Assistant) | FastAPI backend and HTML5 Canvas slingshot frontend implementation | `web/app.py`, `web/static/*` | Verified with automated FastAPI `TestClient` tests (`tests/test_web.py`) and interactive manual playtesting in browser across all terrain, wind, and cloud settings. |
| 4 | Antigravity (AI Coding Assistant) | Training pipeline, validation callbacks, ONNX exporter, and evaluation/plotting scripts | `training/train.py`, `training/export_onnx.py`, `training/evaluate.py`, `training/plot_results.py` | Executed real training runs locally; verified PyTorch-vs-ONNX numerical parity (`max_abs_diff < 1e-6`); cross-checked all CSV/JSON metrics and generated plots against actual terminal training logs. |
| 5 | Antigravity (AI Coding Assistant) | Error analysis interpretation and hyperparameter refinement (`e5_sac_best`) | Analysis & Experiment E5 | Compared AI hypotheses (PPO reward hacking, curriculum rigidity, cloud deflection bottleneck) directly against actual Test Set (`500` levels) and OOD (`100` levels) evaluation metrics. |
| 6 | Antigravity (AI Coding Assistant) | Lightweight Docker containerization for cloud presentation | `Dockerfile`, `requirements-web.txt`, `README.md` | Verified deployment architecture uses ONNX Runtime with exact same `env/physics.py` engine and tested live inference via deployed URL. |

---

## Pertanyaan Refleksi Singkat (untuk Bab 10 / Sesi Tanya Jawab Dosen — Section 22)
- **Kesalahan / masalah yang ditemukan saat verifikasi:**
  - *Contoh nyata dari proyek kita:* Pada unit test awal `tests/test_env.py`, tembakan parabola dengan `t_flight=1.2s` ternyata menyenggol rim kiri karena sudut masuk terlalu landai, dan tes angin mengenai papan basket lalu memantul balik — membuktikan collision detection rim & backboard bekerja realistis, sehingga parameter tes diperbaiki.
  - *Contoh nyata dari eksperimen:* Hipotesis awal bahwa *dense reward* dan *curriculum learning* otomatis lebih baik ternyata **salah** pada PPO (`e1_ppo_shaped` terkena *reward hacking* di `0.4%`) dan *curriculum* (`e3_sac_curriculum` kaku di level berawan `5.2%`). Temuan empiris ini mendorong perancangan `e5_sac_best` (`cloud_rich` + `[128, 128]` + 120k steps).
- **Keputusan akhir yang diambil oleh mahasiswa:**
  - Memilih fokus pada 2 algoritma utama (PPO vs SAC), menyederhanakan mekanik menjadi awan statis + angin horizontal agar intuitif saat demo, serta memilih strategi export ONNX + cloud deployment agar presentasi berjalan mulus di PC kampus.
