# 2D Wind & Obstacle Basketball — Deep Reinforcement Learning

**Course:** COMP6826001 — Deep Learning (Final Project / AOL)  
**Repository:** https://github.com/Thomatomb-git/AOL_DeepL

An end-to-end **Deep Reinforcement Learning (PPO & SAC)** system for **2D Ballistic Trajectory Control** under stochastic horizontal wind, procedural hill/valley terrain, and static bouncy cloud obstacles — paired with an interactive **FastAPI + HTML5 Canvas** web application powered by **ONNX Runtime** for zero-mismatch real-time presentation.

---

## Features
- **Deterministic 2D Physics Engine (`env/physics.py`):** Gravity, horizontal wind ($w_x$), procedural terrain (`flat`, `hill_to_valley`, `valley_to_hill`, `undulating`), 0–3 static elastic-bounce cloud obstacles, backboard, and rim/net scoring.
- **Gymnasium 1-Step Continuous Control Env (`env/basketball_env.py`):** 30-dim normalized observation space and 2D continuous action space `[angle_deg, power]`.
- **Structured Experiments (`training/`):** Baseline PPO (Sparse) vs PPO (Dense) vs SAC (Dense, Curriculum, Larger MLP, Tuned Cloud-Rich) evaluated on fixed **Validation (200)**, **Test (500)**, and **OOD Stress-Test (100)** benchmark sets.
- **Interactive Web Arena (`web/`):** Human slingshot drag mode, AI DRL Agent mode with live model switcher, environment sandbox sliders, and live telemetry.
- **Cloud-Ready Deployment (`Dockerfile`):** PyTorch actors exported to lightweight `.onnx` files (< 1 ms inference, < 100 MB RAM) for free deployment on **Hugging Face Spaces** or **Render.com**.

---

## Quick Start (Local Development — Python 3.12)

### 1. Setup Virtual Environment
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt
```

### 2. Run Unit Tests
```powershell
.\.venv\Scripts\pytest.exe -v
```

### 3. Run Training (with Progress Bar & Auto ONNX Export)
```powershell
# List all experiments
.\.venv\Scripts\python.exe -m training.train --list

# Train all experiments sequentially
.\.venv\Scripts\python.exe -m training.train --all

# Or train a single experiment (e.g., E5 best model)
.\.venv\Scripts\python.exe -m training.train --exp e5_sac_best
```

### 4. Run Evaluation & Generate Report Plots
```powershell
.\.venv\Scripts\python.exe -m training.evaluate
.\.venv\Scripts\python.exe -m training.plot_results
```
Outputs are saved to `results/test_comparison.csv`, `results/evaluation_report.json`, and `results/plots/`.

### 5. Launch Interactive Web App Locally
```powershell
.\.venv\Scripts\uvicorn.exe web.app:app --reload
```
Open **http://localhost:8000** in your browser.

---

## Cloud Deployment (for Campus Presentation)

### Option A: Hugging Face Spaces (Recommended — Free, 16 GB RAM, No Credit Card)
1. Create a free account at https://huggingface.co and click **New Space**.
2. Choose **Space SDK: Docker** (Blank template) and visibility **Public**.
3. Push this repository (including `Dockerfile`, `requirements-web.txt`, `env/`, `web/`, and `models/*.onnx`) to your Hugging Face Space remote, or upload those files directly via the Space web UI.
4. Wait ~1–2 minutes for the Docker build to finish, then open your public Space URL on any browser (including campus PCs!).

### Option B: Render.com (Free Tier — Direct from GitHub)
1. Go to https://render.com → **New Web Service** → connect `Thomatomb-git/AOL_DeepL`.
2. Select **Environment: Docker** and **Instance Type: Free**.
3. Click **Create Web Service**. Render automatically builds the lightweight ONNX container and provides a public `https://*.onrender.com` URL.
