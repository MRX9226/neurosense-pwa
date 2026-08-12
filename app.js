// ===== NEUROSENSE - app.js =====
// Catatan penting: semua "sinyal vital" di sini adalah PERKIRAAN dari pola
// visual (kamera), BUKAN alat medis. Jangan dipakai untuk keputusan medis.

const MODEL_URL = 'https://cdn.jsdelivr.net/gh/justadudewhohacks/face-api.js@master/weights';

const EXPRESSION_META = {
  happy:     { label: 'Senang',   emoji: '😄', color: '#39ff88' },
  sad:       { label: 'Sedih',    emoji: '😢', color: '#00f0ff' },
  angry:     { label: 'Marah',    emoji: '😠', color: '#ff3b5c' },
  fearful:   { label: 'Takut',    emoji: '😨', color: '#b18cff' },
  disgusted: { label: 'Jijik',    emoji: '🤢', color: '#8cff6b' },
  surprised: { label: 'Terkejut', emoji: '😲', color: '#ffe066' },
  neutral:   { label: 'Netral',   emoji: '😐', color: '#6b8394' },
};

// ---- Elemen DOM ----
const video = document.getElementById('video');
const overlay = document.getElementById('overlay');
const ctx = overlay.getContext('2d');
const sampleCanvas = document.getElementById('sample-canvas');
const sampleCtx = sampleCanvas.getContext('2d', { willReadFrequently: true });
const loadingEl = document.getElementById('loading');
const loadingDetail = document.getElementById('loading-detail');
const statusPill = document.getElementById('status-pill');
const permError = document.getElementById('permission-error');
const btnToggle = document.getElementById('btn-toggle');
const btnFlip = document.getElementById('btn-flip');
const btnExport = document.getElementById('btn-export');

const valBpm = document.getElementById('val-bpm');
const subBpm = document.getElementById('sub-bpm');
const valExpr = document.getElementById('val-expr');
const subExpr = document.getElementById('sub-expr');
const valAlert = document.getElementById('val-alert');
const subAlert = document.getElementById('sub-alert');
const valTense = document.getElementById('val-tense');
const subTense = document.getElementById('sub-tense');

let currentStream = null;
let facingMode = 'user';
let isRunning = true;

function setStatus(text, cls) {
  statusPill.textContent = text;
  statusPill.className = '';
  if (cls) statusPill.classList.add(cls);
}

// ---- 1. Setup kamera ----
async function startCamera() {
  if (currentStream) currentStream.getTracks().forEach(t => t.stop());
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: facingMode, width: { ideal: 480 }, height: { ideal: 360 } },
      audio: false,
    });
    currentStream = stream;
    video.srcObject = stream;
    permError.classList.remove('show');
    return new Promise((resolve) => {
      video.onloadedmetadata = () => {
        video.play();
        resizeOverlay();
        resolve();
      };
    });
  } catch (err) {
    console.error('Kamera error:', err);
    permError.classList.add('show');
    throw err;
  }
}

function resizeOverlay() {
  overlay.width = video.videoWidth || video.clientWidth;
  overlay.height = video.videoHeight || video.clientHeight;
  sampleCanvas.width = overlay.width;
  sampleCanvas.height = overlay.height;
}

// ---- 2. Load model AI ----
async function loadModels() {
  loadingDetail.textContent = 'Memuat model deteksi wajah...';
  await faceapi.nets.tinyFaceDetector.loadFromUri(MODEL_URL);
  loadingDetail.textContent = 'Memuat model titik wajah...';
  await faceapi.nets.faceLandmark68TinyNet.loadFromUri(MODEL_URL);
  loadingDetail.textContent = 'Memuat model ekspresi...';
  await faceapi.nets.faceExpressionNet.loadFromUri(MODEL_URL);
}

// =====================================================================
// BAGIAN A: DETAK JANTUNG (rPPG sederhana)
// Prinsip: kulit dahi berubah warna sangat halus mengikuti detak jantung
// (aliran darah). Kita rekam rata-rata warna hijau dahi tiap frame,
// lalu cari pola naik-turunnya buat estimasi berapa kali/menit.
// =====================================================================
let bpmBuffer = []; // { t: timestamp_ms, val: rata2_hijau }
const BPM_WINDOW_MS = 12000; // pakai 12 detik data terakhir
let currentBpm = null;

function sampleForehead(box) {
  // Ambil area dahi: tengah atas kotak wajah
  const fx = box.x + box.width * 0.32;
  const fy = box.y + box.height * 0.08;
  const fw = box.width * 0.36;
  const fh = box.height * 0.14;
  if (fw <= 0 || fh <= 0) return null;

  try {
    sampleCtx.drawImage(video, 0, 0, sampleCanvas.width, sampleCanvas.height);
    const data = sampleCtx.getImageData(fx, fy, fw, fh).data;
    let sumGreen = 0;
    let count = 0;
    for (let i = 0; i < data.length; i += 4) {
      sumGreen += data[i + 1]; // channel hijau
      count++;
    }
    return count > 0 ? sumGreen / count : null;
  } catch (e) {
    return null;
  }
}

function updateBpmBuffer(greenVal) {
  const now = performance.now();
  bpmBuffer.push({ t: now, val: greenVal });
  bpmBuffer = bpmBuffer.filter(p => now - p.t < BPM_WINDOW_MS);
}

function estimateBpm() {
  if (bpmBuffer.length < 30) return null; // butuh cukup data dulu

  // Detrend sederhana: kurangi moving average biar cuma sisa naik-turun halus
  const values = bpmBuffer.map(p => p.val);
  const windowSize = 5;
  const smoothed = [];
  for (let i = 0; i < values.length; i++) {
    const start = Math.max(0, i - windowSize);
    const slice = values.slice(start, i + 1);
    smoothed.push(slice.reduce((a, b) => a + b, 0) / slice.length);
  }
  const detrended = values.map((v, i) => v - smoothed[i]);

  // Hitung berapa kali sinyal naik melewati 0 (proxy jumlah detak)
  let crossings = 0;
  for (let i = 1; i < detrended.length; i++) {
    if (detrended[i - 1] < 0 && detrended[i] >= 0) crossings++;
  }

  const durationSec = (bpmBuffer[bpmBuffer.length - 1].t - bpmBuffer[0].t) / 1000;
  if (durationSec < 5) return null;

  const bpm = (crossings / durationSec) * 60;
  // Batasi ke rentang detak jantung manusia yang wajar
  if (bpm < 40 || bpm > 180) return null;
  return Math.round(bpm);
}

// =====================================================================
// BAGIAN B: KEWASPADAAN (kedipan mata + menguap)
// =====================================================================
const LEFT_EYE_IDX = [36, 37, 38, 39, 40, 41];
const RIGHT_EYE_IDX = [42, 43, 44, 45, 46, 47];
const MOUTH_IDX = { top: 62, bottom: 66, left: 60, right: 64 };

const EAR_CLOSED_THRESHOLD = 0.22;
const MAR_YAWN_THRESHOLD = 0.55;

let eyeClosedFrames = 0;
let blinkCount = 0;
let wasEyeClosed = false;
let blinkTimestamps = [];
let yawnCount = 0;
let yawnTimestamps = [];
let wasYawning = false;

function dist(p1, p2) {
  return Math.hypot(p1.x - p2.x, p1.y - p2.y);
}

function calcEAR(points, idx) {
  const p = idx.map(i => points[i]);
  const vertical1 = dist(p[1], p[5]);
  const vertical2 = dist(p[2], p[4]);
  const horizontal = dist(p[0], p[3]);
  if (horizontal === 0) return 0.3;
  return (vertical1 + vertical2) / (2 * horizontal);
}

function calcMAR(points) {
  const top = points[MOUTH_IDX.top];
  const bottom = points[MOUTH_IDX.bottom];
  const left = points[MOUTH_IDX.left];
  const right = points[MOUTH_IDX.right];
  const vertical = dist(top, bottom);
  const horizontal = dist(left, right);
  if (horizontal === 0) return 0;
  return vertical / horizontal;
}

function updateAlertness(landmarks) {
  const points = landmarks.positions;
  const leftEAR = calcEAR(points, LEFT_EYE_IDX);
  const rightEAR = calcEAR(points, RIGHT_EYE_IDX);
  const avgEAR = (leftEAR + rightEAR) / 2;
  const mar = calcMAR(points);

  const now = performance.now();

  // Deteksi kedip
  const isClosed = avgEAR < EAR_CLOSED_THRESHOLD;
  if (isClosed) {
    eyeClosedFrames++;
  } else {
    if (wasEyeClosed && eyeClosedFrames >= 1) {
      blinkCount++;
      blinkTimestamps.push(now);
    }
    eyeClosedFrames = 0;
  }
  wasEyeClosed = isClosed;
  blinkTimestamps = blinkTimestamps.filter(t => now - t < 60000); // 1 menit terakhir

  // Deteksi menguap
  const isYawning = mar > MAR_YAWN_THRESHOLD;
  if (isYawning && !wasYawning) {
    yawnCount++;
    yawnTimestamps.push(now);
  }
  wasYawning = isYawning;
  yawnTimestamps = yawnTimestamps.filter(t => now - t < 120000); // 2 menit terakhir

  const blinksPerMin = blinkTimestamps.length;
  const recentYawns = yawnTimestamps.length;
  const prolongedClosure = eyeClosedFrames > 15; // mata ketutup lumayan lama

  let alertLevel = 'Segar';
  let alertColor = 'var(--green)';
  if (prolongedClosure || recentYawns >= 2 || blinksPerMin > 30) {
    alertLevel = 'Mengantuk';
    alertColor = 'var(--red)';
  } else if (recentYawns >= 1 || blinksPerMin > 20 || blinksPerMin < 8) {
    alertLevel = 'Mulai Lelah';
    alertColor = 'var(--yellow)';
  }

  valAlert.textContent = alertLevel;
  valAlert.style.color = alertColor;
  subAlert.textContent = `Kedip: ${blinksPerMin}/mnt · Menguap: ${recentYawns}`;

  return { avgEAR, mar, blinksPerMin, alertLevel };
}

// =====================================================================
// BAGIAN C: KETEGANGAN (gabungan ekspresi + detak jantung)
// =====================================================================
function updateTension(expressions, bpm) {
  const fearScore = expressions.fearful || 0;
  const surpriseScore = expressions.surprised || 0;
  const angryScore = expressions.angry || 0;
  const stressExprScore = fearScore + surpriseScore * 0.5 + angryScore * 0.5;

  let bpmFactor = 0;
  if (bpm !== null) {
    if (bpm > 100) bpmFactor = 2;
    else if (bpm > 85) bpmFactor = 1;
  }

  let level = 'Tenang';
  let color = 'var(--green)';
  if (stressExprScore > 0.5 || bpmFactor === 2) {
    level = 'Tegang';
    color = 'var(--red)';
  } else if (stressExprScore > 0.2 || bpmFactor === 1) {
    level = 'Waspada';
    color = 'var(--yellow)';
  }

  valTense.textContent = level;
  valTense.style.color = color;
  subTense.textContent = bpm ? `~${bpm} BPM` : 'Perkiraan';

  return level;
}

// ---- Update panel ekspresi ----
function updateExpressionPanel(expressions) {
  const sorted = Object.entries(expressions).sort((a, b) => b[1] - a[1]);
  const [topKey, topScore] = sorted[0];
  const meta = EXPRESSION_META[topKey];
  valExpr.textContent = `${meta.emoji} ${meta.label}`;
  valExpr.style.color = meta.color;
  subExpr.textContent = Math.round(topScore * 100) + '% yakin';
  return { topKey, topScore };
}

function resetPanels() {
  valBpm.textContent = '-- BPM';
  subBpm.textContent = 'Menunggu wajah...';
  valExpr.textContent = '-';
  subExpr.textContent = '-';
  valAlert.textContent = '-';
  subAlert.textContent = 'Kedip: 0/mnt';
  valTense.textContent = '-';
  subTense.textContent = 'Perkiraan';
}

// =====================================================================
// Riwayat (buat export CSV)
// =====================================================================
let history = [];
let lastLogTime = 0;
const LOG_INTERVAL_MS = 3000;

// ---- Loop deteksi utama ----
let frameCounter = 0;
const DETECT_EVERY_N_FRAMES = 3;

async function detectLoop() {
  if (!isRunning) { requestAnimationFrame(detectLoop); return; }
  if (video.readyState < 2) { requestAnimationFrame(detectLoop); return; }

  frameCounter++;

  if (frameCounter % DETECT_EVERY_N_FRAMES === 0) {
    const results = await faceapi
      .detectAllFaces(video, new faceapi.TinyFaceDetectorOptions())
      .withFaceLandmarks(true)
      .withFaceExpressions();

    ctx.clearRect(0, 0, overlay.width, overlay.height);

    if (results && results.length > 0) {
      // Wajah utama = kotak terbesar
      let mainResult = results[0];
      let biggestArea = 0;
      results.forEach(r => {
        const area = r.detection.box.width * r.detection.box.height;
        if (area > biggestArea) { biggestArea = area; mainResult = r; }
      });

      // Gambar kotak semua wajah
      results.forEach(r => {
        const { x, y, width, height } = r.detection.box;
        const isMain = r === mainResult;
        ctx.strokeStyle = isMain ? '#00f0ff' : 'rgba(0,240,255,0.35)';
        ctx.lineWidth = isMain ? 2.5 : 1.5;
        ctx.strokeRect(x, y, width, height);
      });

      // --- Sampling BPM dari dahi wajah utama ---
      const greenVal = sampleForehead(mainResult.detection.box);
      if (greenVal !== null) updateBpmBuffer(greenVal);
      currentBpm = estimateBpm();
      if (currentBpm) {
        valBpm.textContent = currentBpm + ' BPM';
        subBpm.textContent = 'Estimasi rPPG';
      } else {
        subBpm.textContent = `Mengukur... (${bpmBuffer.length}/30)`;
      }

      // --- Ekspresi ---
      const exprInfo = updateExpressionPanel(mainResult.expressions);

      // --- Kewaspadaan ---
      const alertInfo = updateAlertness(mainResult.landmarks);

      // --- Ketegangan ---
      const tenseLevel = updateTension(mainResult.expressions, currentBpm);

      setStatus(`${results.length} wajah`, 'ready');

      // --- Catat riwayat ---
      const now = performance.now();
      if (now - lastLogTime > LOG_INTERVAL_MS) {
        lastLogTime = now;
        history.push({
          waktu: new Date().toISOString(),
          jumlah_wajah: results.length,
          ekspresi: EXPRESSION_META[exprInfo.topKey].label,
          skor_ekspresi: Math.round(exprInfo.topScore * 100),
          bpm: currentBpm || '-',
          kewaspadaan: alertInfo.alertLevel,
          ketegangan: tenseLevel,
        });
      }
    } else {
      setStatus('Cari wajah...', '');
      resetPanels();
    }
  }

  requestAnimationFrame(detectLoop);
}

// ---- Kontrol tombol ----
btnToggle.addEventListener('click', () => {
  isRunning = !isRunning;
  if (isRunning) {
    btnToggle.textContent = '⏸ Jeda';
    btnToggle.classList.remove('off');
  } else {
    btnToggle.textContent = '▶ Lanjut';
    btnToggle.classList.add('off');
    ctx.clearRect(0, 0, overlay.width, overlay.height);
  }
});

btnFlip.addEventListener('click', async () => {
  facingMode = facingMode === 'environment' ? 'user' : 'environment';
  setStatus('Ganti kamera...', '');
  bpmBuffer = [];
  await startCamera();
});

btnExport.addEventListener('click', () => {
  if (history.length === 0) {
    alert('Belum ada data yang tercatat. Coba tunggu beberapa detik dengan wajah terlihat kamera.');
    return;
  }
  const header = 'Waktu,Jumlah Wajah,Ekspresi,Skor Ekspresi (%),BPM,Kewaspadaan,Ketegangan\n';
  const rows = history.map(h =>
    `${h.waktu},${h.jumlah_wajah},${h.ekspresi},${h.skor_ekspresi},${h.bpm},${h.kewaspadaan},${h.ketegangan}`
  ).join('\n');
  const csvContent = header + rows;
  const blob = new Blob([csvContent], { type: 'text/csv;charset=utf-8;' });
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  const timestamp = new Date().toISOString().replace(/[:.]/g, '-');
  link.href = url;
  link.download = `neurosense-${timestamp}.csv`;
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  URL.revokeObjectURL(url);
});

window.addEventListener('resize', resizeOverlay);
window.addEventListener('orientationchange', () => setTimeout(resizeOverlay, 300));

// ---- Inisialisasi ----
async function init() {
  try {
    setStatus('Memuat model...', '');
    await loadModels();

    loadingDetail.textContent = 'Meminta izin kamera...';
    await startCamera();

    loadingEl.classList.add('hidden');
    setStatus('Aktif', 'ready');
    detectLoop();

    if ('serviceWorker' in navigator) {
      navigator.serviceWorker.register('service-worker.js').catch(err => {
        console.warn('Service worker gagal daftar:', err);
      });
    }
  } catch (err) {
    console.error('Init error:', err);
    setStatus('Error', 'error');
    loadingEl.classList.add('hidden');
  }
}

init();
