/* 2D Wind & Obstacle Basketball — Interactive HTML5 Canvas Client */

const ARENA_W = 800;
const ARENA_H = 500;
const BALL_R = 12;
const HOOP_R = 24;
const MIN_ANGLE = 10;
const MAX_ANGLE = 85;
const MAX_DRAG_PX = 135;

const canvas = document.getElementById("game-canvas");
const ctx = canvas.getContext("2d");

// DOM Elements
const statShotsEl = document.getElementById("stat-shots");
const statScoredEl = document.getElementById("stat-scored");
const statRateEl = document.getElementById("stat-rate");
const windReadoutEl = document.getElementById("wind-readout");
const terrainReadoutEl = document.getElementById("terrain-readout");
const cloudsReadoutEl = document.getElementById("clouds-readout");
const difficultyReadoutEl = document.getElementById("difficulty-readout");
const resultBannerEl = document.getElementById("result-banner");
const canvasHintEl = document.getElementById("canvas-hint");

const tabHuman = document.getElementById("tab-human");
const tabAI = document.getElementById("tab-ai");
const aiControlsEl = document.getElementById("ai-controls");
const modelSelectEl = document.getElementById("model-select");
const btnAIShoot = document.getElementById("btn-ai-shoot");
const btnAutoPlay = document.getElementById("btn-autoplay");
const btnNewLevel = document.getElementById("btn-new-level");
const btnRetry = document.getElementById("btn-retry");

const difficultySelect = document.getElementById("difficulty-select");
const terrainSelect = document.getElementById("terrain-select");
const windOverrideToggle = document.getElementById("wind-override-toggle");
const windSlider = document.getElementById("wind-slider");
const windSliderVal = document.getElementById("wind-slider-val");
const cloudsSelect = document.getElementById("clouds-select");
const hitboxToggle = document.getElementById("hitbox-toggle");

const teleAngle = document.getElementById("tele-angle");
const telePower = document.getElementById("tele-power");
const teleDist = document.getElementById("tele-dist");
const teleBounces = document.getElementById("tele-bounces");
const teleInfer = document.getElementById("tele-infer");
const teleOutcome = document.getElementById("tele-outcome");

// App State
let mode = "human"; // "human" | "ai"
let currentLevel = null;
let lastResult = null;
let animFrameIdx = 0;
let isAnimating = false;
let autoPlayActive = false;
let autoPlayTimer = null;

let sessionShots = 0;
let sessionScored = 0;

// Slingshot Drag State
let isDragging = false;
let dragAngle = 45;
let dragPower = 0.5;
let ballAngleVisual = 0;

// Ambient Wind Streaks
const windParticles = Array.from({ length: 28 }, () => ({
  x: Math.random() * ARENA_W,
  y: Math.random() * (ARENA_H - 110) + 20,
  len: 18 + Math.random() * 28,
  alpha: 0.12 + Math.random() * 0.22,
}));

// Convert physics Y (bottom-up) to Canvas Y (top-down)
function toCanvasY(y) {
  return ARENA_H - y;
}

function getCanvasCoords(evt) {
  const rect = canvas.getBoundingClientRect();
  const scaleX = ARENA_W / rect.width;
  const scaleY = ARENA_H / rect.height;
  const clientX = evt.touches ? evt.touches[0].clientX : evt.clientX;
  const clientY = evt.touches ? evt.touches[0].clientY : evt.clientY;
  return {
    x: (clientX - rect.left) * scaleX,
    y: ARENA_H - (clientY - rect.top) * scaleY, // physics coords (y-up)
  };
}

async function fetchModels() {
  const res = await fetch("/api/models");
  const data = await res.json();
  modelSelectEl.innerHTML = "";
  for (const m of data.models) {
    const opt = document.createElement("option");
    opt.value = m.id;
    opt.textContent = m.label;
    modelSelectEl.appendChild(opt);
  }
}

async function loadNewLevel() {
  hideBanner();
  isAnimating = false;
  lastResult = null;

  const payload = {
    difficulty: difficultySelect.value,
    terrain_type: terrainSelect.value,
    wind_x: windOverrideToggle.checked ? Number(windSlider.value) : null,
    num_clouds: cloudsSelect.value === "auto" ? null : Number(cloudsSelect.value),
  };

  const res = await fetch("/api/level", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await res.json();
  currentLevel = data.level;
  updateLevelHUD();
}

function updateLevelHUD() {
  if (!currentLevel) return;
  const wx = currentLevel.wind_x;
  let windLabel = "Calm (0)";
  if (wx > 3) windLabel = `→ +${wx.toFixed(0)} px/s²`;
  else if (wx < -3) windLabel = `← ${wx.toFixed(0)} px/s²`;

  windReadoutEl.textContent = windLabel;
  terrainReadoutEl.textContent = currentLevel.terrain.terrain_type.replaceAll("_", " ");
  cloudsReadoutEl.textContent = `${currentLevel.clouds.length}`;
  difficultyReadoutEl.textContent = currentLevel.difficulty.toUpperCase();
}

function updateStats(scored) {
  sessionShots += 1;
  if (scored) sessionScored += 1;
  statShotsEl.textContent = sessionShots;
  statScoredEl.textContent = sessionScored;
  const rate = sessionShots > 0 ? (sessionScored / sessionShots) * 100 : 0;
  statRateEl.textContent = `${rate.toFixed(1)}%`;
}

function updateTelemetry(result, inferenceMs) {
  teleAngle.textContent = `${result.angle_deg.toFixed(1)}°`;
  telePower.textContent = `${(result.power * 100).toFixed(1)}%`;
  teleDist.textContent = `${result.min_dist_to_hoop.toFixed(1)} px`;
  teleBounces.textContent = `${result.cloud_bounces}`;
  teleInfer.textContent = inferenceMs != null ? `${inferenceMs.toFixed(2)} ms` : "Human";
  teleOutcome.textContent = result.scored
    ? result.swish
      ? "SWISH"
      : result.cloud_bounces > 0
      ? "TRICK SHOT"
      : "SCORED"
    : result.end_reason.toUpperCase();
}

function showBanner(result) {
  resultBannerEl.classList.remove("hidden", "scored", "missed");
  if (result.scored) {
    resultBannerEl.classList.add("scored");
    if (result.swish) resultBannerEl.textContent = "🎯 SWISH!";
    else if (result.cloud_bounces > 0) resultBannerEl.textContent = "☁️ CLOUD TRICK SHOT!";
    else resultBannerEl.textContent = "🏀 SCORED!";
  } else {
    resultBannerEl.classList.add("missed");
    resultBannerEl.textContent = `MISSED (${result.min_dist_to_hoop.toFixed(0)} px away)`;
  }
}

function hideBanner() {
  resultBannerEl.classList.add("hidden");
}

async function fireHumanShot(angleDeg, power) {
  if (!currentLevel || isAnimating) return;
  hideBanner();
  const res = await fetch("/api/shoot", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ level: currentLevel, angle_deg: angleDeg, power }),
  });
  const data = await res.json();
  startShotAnimation(data.result, null);
}

async function fireAIShot() {
  if (!currentLevel || isAnimating) return;
  hideBanner();
  const res = await fetch("/api/ai-shoot", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ level: currentLevel, model_id: modelSelectEl.value }),
  });
  const data = await res.json();
  dragAngle = data.result.angle_deg;
  dragPower = data.result.power;
  startShotAnimation(data.result, data.inference_ms);
}

function startShotAnimation(result, inferenceMs) {
  lastResult = result;
  animFrameIdx = 0;
  isAnimating = true;
  ballAngleVisual = 0;
  updateTelemetry(result, inferenceMs);
}

// Drawing helpers
function drawBackground() {
  const grad = ctx.createLinearGradient(0, 0, 0, ARENA_H);
  grad.addColorStop(0, "#0c1930");
  grad.addColorStop(0.55, "#16355a");
  grad.addColorStop(1, "#2a5d8a");
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, ARENA_W, ARENA_H);

  // Wind streaks
  const wx = currentLevel ? currentLevel.wind_x : 0;
  if (Math.abs(wx) > 3) {
    const speed = wx * 0.032;
    ctx.strokeStyle = "#bae6fd";
    ctx.lineWidth = 1.5;
    for (const p of windParticles) {
      p.x += speed;
      if (p.x > ARENA_W + 40) p.x = -40;
      if (p.x < -40) p.x = ARENA_W + 40;
      ctx.globalAlpha = p.alpha * Math.min(1, Math.abs(wx) / 100);
      ctx.beginPath();
      ctx.moveTo(p.x, p.y);
      ctx.lineTo(p.x + (wx > 0 ? p.len : -p.len), p.y);
      ctx.stroke();
    }
    ctx.globalAlpha = 1;
  }
}

function drawTerrain() {
  if (!currentLevel) return;
  const heights = currentLevel.terrain.heights;
  const n = heights.length;

  ctx.beginPath();
  ctx.moveTo(0, ARENA_H);
  for (let i = 0; i < n; i++) {
    const x = (i / (n - 1)) * ARENA_W;
    const y = toCanvasY(heights[i]);
    ctx.lineTo(x, y);
  }
  ctx.lineTo(ARENA_W, ARENA_H);
  ctx.closePath();

  const groundGrad = ctx.createLinearGradient(0, ARENA_H - 220, 0, ARENA_H);
  groundGrad.addColorStop(0, "#15803d");
  groundGrad.addColorStop(0.25, "#166534");
  groundGrad.addColorStop(1, "#1e293b");
  ctx.fillStyle = groundGrad;
  ctx.fill();

  // Grass highlight edge
  ctx.beginPath();
  for (let i = 0; i < n; i++) {
    const x = (i / (n - 1)) * ARENA_W;
    const y = toCanvasY(heights[i]);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.strokeStyle = "#4ade80";
  ctx.lineWidth = 3;
  ctx.stroke();
}

function drawClouds() {
  if (!currentLevel) return;
  for (const c of currentLevel.clouds) {
    const cx = c.x;
    const cy = toCanvasY(c.y);
    const w = c.width;
    const h = c.height;

    // Fluffy cloud body composed of overlapping circles inside AABB
    ctx.save();
    ctx.fillStyle = "rgba(241, 245, 249, 0.92)";
    ctx.shadowColor = "rgba(15, 23, 42, 0.35)";
    ctx.shadowBlur = 10;

    const rMain = h * 0.52;
    ctx.beginPath();
    ctx.roundRect(cx - w / 2, cy - h / 2, w, h, h * 0.45);
    ctx.fill();

    ctx.beginPath();
    ctx.arc(cx - w * 0.22, cy - h * 0.18, rMain * 0.85, 0, Math.PI * 2);
    ctx.arc(cx + w * 0.04, cy - h * 0.28, rMain * 0.98, 0, Math.PI * 2);
    ctx.arc(cx + w * 0.26, cy - h * 0.14, rMain * 0.78, 0, Math.PI * 2);
    ctx.fill();

    ctx.shadowBlur = 0;
    ctx.strokeStyle = "rgba(148, 163, 184, 0.6)";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.roundRect(cx - w / 2, cy - h / 2, w, h, h * 0.45);
    ctx.stroke();

    if (hitboxToggle.checked) {
      ctx.strokeStyle = "#facc15";
      ctx.lineWidth = 1.5;
      ctx.setLineDash([4, 3]);
      ctx.strokeRect(cx - w / 2, cy - h / 2, w, h);
      ctx.setLineDash([]);
    }
    ctx.restore();
  }
}

function drawHoop() {
  if (!currentLevel) return;
  const hx = currentLevel.hoop_x;
  const hy = toCanvasY(currentLevel.hoop_y);
  const bbX = hx + HOOP_R + 4;

  // Support Pole
  ctx.fillStyle = "#64748b";
  ctx.fillRect(bbX + 4, hy - 10, 8, ARENA_H - (hy - 10));

  // Backboard
  ctx.fillStyle = "#f8fafc";
  ctx.fillRect(bbX, hy - 58, 8, 70);
  ctx.strokeStyle = "#ef4444";
  ctx.lineWidth = 2;
  ctx.strokeRect(bbX, hy - 34, 8, 28);

  // Net lines
  ctx.strokeStyle = "rgba(255, 255, 255, 0.75)";
  ctx.lineWidth = 1.4;
  for (let i = -3; i <= 3; i++) {
    const topX = hx + (i / 3) * (HOOP_R - 2);
    const botX = hx + (i / 3) * (HOOP_R * 0.58);
    ctx.beginPath();
    ctx.moveTo(topX, hy);
    ctx.lineTo(botX, hy + 34);
    ctx.stroke();
  }
  ctx.beginPath();
  ctx.moveTo(hx - HOOP_R + 4, hy + 12);
  ctx.lineTo(hx + HOOP_R - 4, hy + 12);
  ctx.moveTo(hx - HOOP_R + 7, hy + 24);
  ctx.lineTo(hx + HOOP_R - 7, hy + 24);
  ctx.stroke();

  // Rim bar + endpoints
  ctx.strokeStyle = "#f97316";
  ctx.lineWidth = 5;
  ctx.lineCap = "round";
  ctx.beginPath();
  ctx.moveTo(hx - HOOP_R, hy);
  ctx.lineTo(hx + HOOP_R, hy);
  ctx.stroke();

  if (hitboxToggle.checked) {
    ctx.fillStyle = "#ef4444";
    ctx.beginPath();
    ctx.arc(hx - HOOP_R, hy, 4, 0, Math.PI * 2);
    ctx.arc(hx + HOOP_R, hy, 4, 0, Math.PI * 2);
    ctx.fill();
  }
}

function drawTrajectoryTrail() {
  if (!lastResult || !lastResult.trajectory.length) return;
  const maxIdx = isAnimating ? Math.min(animFrameIdx, lastResult.trajectory.length - 1) : lastResult.trajectory.length - 1;

  ctx.save();
  ctx.strokeStyle = "rgba(251, 146, 60, 0.75)";
  ctx.lineWidth = 2.5;
  ctx.setLineDash([5, 5]);
  ctx.beginPath();
  for (let i = 0; i <= maxIdx; i++) {
    const [tx, ty] = lastResult.trajectory[i];
    const cy = toCanvasY(ty);
    if (i === 0) ctx.moveTo(tx, cy);
    else ctx.lineTo(tx, cy);
  }
  ctx.stroke();
  ctx.setLineDash([]);

  // Bounce markers
  for (const ev of lastResult.bounce_events || []) {
    if (ev.frame <= maxIdx) {
      ctx.beginPath();
      ctx.arc(ev.x, toCanvasY(ev.y), 9, 0, Math.PI * 2);
      ctx.strokeStyle = ev.type === "cloud" ? "#38bdf8" : "#facc15";
      ctx.lineWidth = 2;
      ctx.stroke();
    }
  }
  ctx.restore();
}

function drawSlingshotAim() {
  if (!currentLevel || !isDragging) return;
  const bx = currentLevel.ball_x;
  const by = toCanvasY(currentLevel.ball_y);
  const rad = (dragAngle * Math.PI) / 180;
  const pullLen = 28 + dragPower * 95;

  // Backward pull handle
  const pullX = bx - Math.cos(rad) * pullLen;
  const pullY = by + Math.sin(rad) * pullLen;

  // Forward launch arrow
  const arrowLen = 38 + dragPower * 105;
  const tipX = bx + Math.cos(rad) * arrowLen;
  const tipY = by - Math.sin(rad) * arrowLen;

  ctx.save();
  // Pull band
  ctx.strokeStyle = "rgba(248, 250, 252, 0.55)";
  ctx.lineWidth = 3;
  ctx.beginPath();
  ctx.moveTo(pullX, pullY);
  ctx.lineTo(bx, by);
  ctx.stroke();

  // Launch arrow
  ctx.strokeStyle = "#facc15";
  ctx.lineWidth = 3.5;
  ctx.beginPath();
  ctx.moveTo(bx, by);
  ctx.lineTo(tipX, tipY);
  ctx.stroke();

  // Arrowhead
  const headLen = 12;
  ctx.fillStyle = "#facc15";
  ctx.beginPath();
  ctx.moveTo(tipX, tipY);
  ctx.lineTo(tipX - headLen * Math.cos(rad - 0.45), tipY + headLen * Math.sin(rad - 0.45));
  ctx.lineTo(tipX - headLen * Math.cos(rad + 0.45), tipY + headLen * Math.sin(rad + 0.45));
  ctx.closePath();
  ctx.fill();

  // Live Angle & Power Badge
  const label = `${dragAngle.toFixed(1)}° | ${(dragPower * 100).toFixed(0)}%`;
  ctx.font = "bold 12px Inter, sans-serif";
  const textW = ctx.measureText(label).width;
  ctx.fillStyle = "rgba(15, 23, 42, 0.88)";
  ctx.beginPath();
  ctx.roundRect(bx - textW / 2 - 8, by - 46, textW + 16, 22, 6);
  ctx.fill();
  ctx.fillStyle = "#facc15";
  ctx.fillText(label, bx - textW / 2, by - 31);
  ctx.restore();
}

function drawBasketball(x, y, rot) {
  const cy = toCanvasY(y);
  ctx.save();
  ctx.translate(x, cy);
  ctx.rotate(rot);

  // Main sphere
  const grad = ctx.createRadialGradient(-4, -4, 2, 0, 0, BALL_R);
  grad.addColorStop(0, "#fb923c");
  grad.addColorStop(1, "#c2410c");
  ctx.fillStyle = grad;
  ctx.beginPath();
  ctx.arc(0, 0, BALL_R, 0, Math.PI * 2);
  ctx.fill();

  // Seams
  ctx.strokeStyle = "#1f2937";
  ctx.lineWidth = 1.4;
  ctx.beginPath();
  ctx.arc(0, 0, BALL_R, 0, Math.PI * 2);
  ctx.moveTo(-BALL_R, 0);
  ctx.lineTo(BALL_R, 0);
  ctx.moveTo(0, -BALL_R);
  ctx.lineTo(0, BALL_R);
  ctx.stroke();

  ctx.restore();
}

function renderLoop() {
  drawBackground();
  drawTerrain();
  drawClouds();
  drawHoop();
  drawTrajectoryTrail();
  drawSlingshotAim();

  if (currentLevel) {
    let bx = currentLevel.ball_x;
    let by = currentLevel.ball_y;

    if (lastResult && lastResult.trajectory.length > 0) {
      const idx = Math.min(animFrameIdx, lastResult.trajectory.length - 1);
      [bx, by] = lastResult.trajectory[idx];

      if (isAnimating) {
        ballAngleVisual += 0.16;
        animFrameIdx += 1;
        if (animFrameIdx >= lastResult.trajectory.length) {
          isAnimating = false;
          updateStats(lastResult.scored);
          showBanner(lastResult);
          if (autoPlayActive && mode === "ai") {
            autoPlayTimer = setTimeout(async () => {
              if (!autoPlayActive) return;
              await loadNewLevel();
              await fireAIShot();
            }, 950);
          }
        }
      }
    }
    drawBasketball(bx, by, ballAngleVisual);
  }

  requestAnimationFrame(renderLoop);
}

// Slingshot Pointer Events
function onPointerDown(evt) {
  if (mode !== "human" || !currentLevel || isAnimating) return;
  const pt = getCanvasCoords(evt);
  const dist = Math.hypot(pt.x - currentLevel.ball_x, pt.y - currentLevel.ball_y);
  if (dist <= 75) {
    isDragging = true;
    lastResult = null;
    hideBanner();
    updateDrag(pt);
  }
}

function onPointerMove(evt) {
  if (!isDragging || !currentLevel) return;
  evt.preventDefault();
  updateDrag(getCanvasCoords(evt));
}

function onPointerUp() {
  if (!isDragging) return;
  isDragging = false;
  fireHumanShot(dragAngle, dragPower);
}

function updateDrag(pt) {
  // Pull backward -> launch vector is opposite (ball - pointer)
  const dx = currentLevel.ball_x - pt.x;
  const dy = currentLevel.ball_y - pt.y;
  const dist = Math.hypot(dx, dy);
  const rawAngle = (Math.atan2(dy, dx) * 180) / Math.PI;
  dragAngle = Math.max(MIN_ANGLE, Math.min(MAX_ANGLE, rawAngle));
  dragPower = Math.max(0.05, Math.min(1.0, dist / MAX_DRAG_PX));
}

canvas.addEventListener("mousedown", onPointerDown);
window.addEventListener("mousemove", onPointerMove);
window.addEventListener("mouseup", onPointerUp);
canvas.addEventListener("touchstart", onPointerDown, { passive: false });
window.addEventListener("touchmove", onPointerMove, { passive: false });
window.addEventListener("touchend", onPointerUp);

// UI Button Handlers
tabHuman.addEventListener("click", () => {
  mode = "human";
  stopAutoPlay();
  tabHuman.classList.add("active");
  tabAI.classList.remove("active");
  aiControlsEl.classList.add("hidden");
  canvasHintEl.textContent = "Drag backward from the basketball to aim & release to shoot";
});

tabAI.addEventListener("click", () => {
  mode = "ai";
  tabAI.classList.add("active");
  tabHuman.classList.remove("active");
  aiControlsEl.classList.remove("hidden");
  canvasHintEl.textContent = "AI Mode: Choose a model and click 'AI Shoot' or 'Auto-Play'";
});

function stopAutoPlay() {
  autoPlayActive = false;
  if (autoPlayTimer) clearTimeout(autoPlayTimer);
  btnAutoPlay.textContent = "▶ Auto-Play";
}

btnAIShoot.addEventListener("click", () => {
  stopAutoPlay();
  fireAIShot();
});

btnAutoPlay.addEventListener("click", async () => {
  if (autoPlayActive) {
    stopAutoPlay();
  } else {
    autoPlayActive = true;
    btnAutoPlay.textContent = "⏹ Stop Auto";
    if (!isAnimating) {
      await fireAIShot();
    }
  }
});

btnNewLevel.addEventListener("click", () => {
  stopAutoPlay();
  loadNewLevel();
});

btnRetry.addEventListener("click", () => {
  stopAutoPlay();
  isAnimating = false;
  lastResult = null;
  hideBanner();
});

windOverrideToggle.addEventListener("change", () => {
  windSlider.disabled = !windOverrideToggle.checked;
});

windSlider.addEventListener("input", () => {
  windSliderVal.textContent = `${windSlider.value} px/s²`;
});

// Boot
(async () => {
  await fetchModels();
  await loadNewLevel();
  renderLoop();
})();
