"""
============================================================
SISTEM PRESENSI BERBASIS DETEKSI WAJAH
YOLOv8 + FaceNet512 + Flask (Local - Windows)
============================================================
Cara menjalankan:
1. Buka terminal di VSCode
2. Aktifkan venv: venv311\Scripts\activate
3. Install: pip install flask opencv-python ultralytics deepface tf-keras tensorflow-cpu
4. Jalankan: python app_presensi_flask.py
5. Buka browser: http://localhost:5000
============================================================
"""

from flask import Flask, render_template_string, Response, jsonify, request
import cv2
import numpy as np
import pickle
import sqlite3
import json
import os
import time
import threading
from datetime import datetime
from deepface import DeepFace
from ultralytics import YOLO

# ============================================================
# KONFIGURASI PATH
# ============================================================
BASE_DIR       = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH     = os.path.join(BASE_DIR, 'model', 'yolov8_best.pt')
EMBEDDING_PATH = os.path.join(BASE_DIR, 'model', 'database_embedding.pkl')
NIM_PATH       = os.path.join(BASE_DIR, 'model', 'daftar_nim.json')
DB_PATH        = os.path.join(BASE_DIR, 'data', 'presensi.db')

os.makedirs(os.path.join(BASE_DIR, 'model'), exist_ok=True)
os.makedirs(os.path.join(BASE_DIR, 'data'),  exist_ok=True)

# ============================================================
# KONFIGURASI SISTEM
# ============================================================
THRESHOLD_EUCLIDEAN = 10.0
CONFIDENCE_YOLO     = 0.5
COOLDOWN_DETIK      = 5

# Suppress TensorFlow warnings
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL']  = '3'

app = Flask(__name__)

# ============================================================
# STATE GLOBAL (thread-safe)
# ============================================================
kamera_state = {
    'aktif'        : False,
    'index'        : 0,
    'cap'          : None,
    'lock'         : threading.Lock(),
    'frame'        : None,
    'log_terbaru'  : [],
    'cooldown'     : {},
    'threshold'    : THRESHOLD_EUCLIDEAN,
    'conf_yolo'    : CONFIDENCE_YOLO,
    'fps'          : 0.0,
    'status_msg'   : '',
    'status_type'  : '',
}

# ============================================================
# LOAD MODEL (sekali saat startup)
# ============================================================
print("⏳ Loading model YOLOv8...")
try:
    model_yolo = YOLO(MODEL_PATH)
    print("✅ Model YOLOv8 berhasil dimuat")
except Exception as e:
    model_yolo = None
    print(f"❌ Gagal load model: {e}")

print("⏳ Loading database embedding...")
try:
    with open(EMBEDDING_PATH, 'rb') as f:
        database_embedding = pickle.load(f)
    with open(NIM_PATH, 'r') as f:
        daftar_nim = json.load(f)
    print(f"✅ Database dimuat: {len(daftar_nim)} subjek")
except Exception as e:
    database_embedding = {}
    daftar_nim         = []
    print(f"❌ Gagal load database: {e}")

# ============================================================
# DATABASE SQLite
# ============================================================
def init_database():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS presensi (
            id               INTEGER PRIMARY KEY AUTOINCREMENT,
            nim              TEXT    NOT NULL,
            nama             TEXT    NOT NULL,
            waktu_hadir      TEXT    NOT NULL,
            tanggal          TEXT    NOT NULL,
            status           TEXT    DEFAULT 'Hadir',
            confidence_score REAL,
            jarak_euclidean  REAL,
            fps              REAL,
            kamera_index     INTEGER
        )
    """)
    conn.commit()
    conn.close()


def catat_presensi(nim, nama, confidence, jarak, fps, kamera_index=0):
    now     = datetime.now()
    waktu   = now.strftime("%H:%M:%S")
    tanggal = now.strftime("%Y-%m-%d")
    conn    = sqlite3.connect(DB_PATH)
    c       = conn.cursor()
    c.execute("SELECT id FROM presensi WHERE nim=? AND tanggal=?", (nim, tanggal))
    if c.fetchone():
        conn.close()
        return False, "Sudah presensi hari ini"
    c.execute("""
        INSERT INTO presensi
        (nim,nama,waktu_hadir,tanggal,status,confidence_score,jarak_euclidean,fps,kamera_index)
        VALUES (?,?,?,?,'Hadir',?,?,?,?)
    """, (nim, nama, waktu, tanggal, confidence, jarak, fps, kamera_index))
    conn.commit()
    conn.close()
    return True, waktu


def get_rekap(tanggal=None):
    conn = sqlite3.connect(DB_PATH)
    c    = conn.cursor()
    if tanggal:
        c.execute("SELECT * FROM presensi WHERE tanggal=? ORDER BY waktu_hadir DESC", (tanggal,))
    else:
        c.execute("SELECT * FROM presensi ORDER BY tanggal DESC, waktu_hadir DESC")
    rows    = c.fetchall()
    columns = [d[0] for d in c.description]
    conn.close()
    return [dict(zip(columns, r)) for r in rows]


# ============================================================
# PENGENALAN WAJAH
# ============================================================
def kenali_wajah(img_crop, threshold):
    try:
        result   = DeepFace.represent(
            img_path=img_crop, model_name='Facenet512',
            enforce_detection=False, detector_backend='skip'
        )
        emb_test = np.array(result[0]['embedding'])
    except Exception:
        return None, None, float('inf'), 0.0, False

    jarak_min, nim_terbaik = float('inf'), None
    for nim_key, embeddings in database_embedding.items():
        for emb in embeddings:
            j = np.linalg.norm(emb_test - np.array(emb))
            if j < jarak_min:
                jarak_min, nim_terbaik = j, nim_key

    dikenali   = jarak_min <= threshold
    confidence = max(0.0, min(1.0, 1.0 - (jarak_min / (threshold * 2))))

    if nim_terbaik and '_' in nim_terbaik:
        parts = nim_terbaik.split('_', 1)
        nim, nama = parts[0], parts[1]
    else:
        nim = nama = nim_terbaik or "Unknown"

    return nim, nama, jarak_min, confidence, dikenali


# ============================================================
# THREAD KAMERA — berjalan di background
# ============================================================
def thread_kamera():
    """Thread utama yang membaca frame kamera dan melakukan deteksi."""
    global kamera_state

    idx = kamera_state['index']
    cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(idx)
    if not cap.isOpened():
        kamera_state['aktif']      = False
        kamera_state['status_msg'] = f'Kamera {idx} tidak dapat dibuka'
        kamera_state['status_type']= 'error'
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)

    fps_history = []
    last_time   = time.time()
    frame_count = 0

    kamera_state['status_msg']  = f'Kamera {idx} aktif'
    kamera_state['status_type'] = 'success'

    while kamera_state['aktif']:
        ret, frame = cap.read()
        if not ret or frame is None:
            break

        frame_count += 1

        # Hitung FPS
        now = time.time()
        fps = 1.0 / max(now - last_time, 1e-6)
        fps_history.append(fps)
        if len(fps_history) > 30:
            fps_history.pop(0)
        fps_avg            = sum(fps_history) / len(fps_history)
        kamera_state['fps'] = fps_avg
        last_time           = now

        # Proses YOLO + FaceNet setiap 2 frame (skip 1)
        if frame_count % 2 == 0 and model_yolo:
            threshold = kamera_state['threshold']
            conf      = kamera_state['conf_yolo']

            # Resize untuk proses (lebih cepat)
            frame_kecil = cv2.resize(frame, (416, 416))
            results     = model_yolo(frame_kecil, conf=conf, verbose=False)

            scale_x = frame.shape[1] / 416
            scale_y = frame.shape[0] / 416

            for result in results:
                for box in result.boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    # Scale balik ke ukuran asli
                    x1 = int(x1 * scale_x); x2 = int(x2 * scale_x)
                    y1 = int(y1 * scale_y); y2 = int(y2 * scale_y)

                    pad  = 10
                    crop = frame[max(0,y1-pad):min(frame.shape[0],y2+pad),
                                 max(0,x1-pad):min(frame.shape[1],x2+pad)]
                    if crop.size == 0:
                        continue

                    nim, nama, jarak, confidence, dikenali = kenali_wajah(crop, threshold)

                    warna = (0,200,0) if dikenali else (0,0,200)
                    label = f"{nama} ({confidence*100:.0f}%)" if dikenali else "Tidak dikenal"

                    if dikenali:
                        now_det  = time.time()
                        last_det = kamera_state['cooldown'].get(nim, 0)
                        if now_det - last_det > COOLDOWN_DETIK:
                            kamera_state['cooldown'][nim] = now_det
                            berhasil, pesan = catat_presensi(
                                nim, nama, confidence, jarak, fps_avg, idx
                            )
                            log_entry = {
                                'nama'      : nama,
                                'nim'       : nim,
                                'waktu'     : pesan if berhasil else datetime.now().strftime("%H:%M:%S"),
                                'confidence': f"{confidence*100:.0f}%",
                                'status'    : 'Berhasil' if berhasil else 'Sudah presensi',
                                'warna'     : '#28a745' if berhasil else '#ffc107',
                            }
                            kamera_state['log_terbaru'].insert(0, log_entry)
                            kamera_state['log_terbaru'] = kamera_state['log_terbaru'][:20]
                            kamera_state['status_msg']  = (
                                f'✅ {nama} presensi pukul {pesan}' if berhasil
                                else f'⚠️ {nama} sudah presensi hari ini'
                            )
                            kamera_state['status_type'] = 'success' if berhasil else 'warning'

                    cv2.rectangle(frame,(x1,y1),(x2,y2),warna,2)
                    (tw,th),_ = cv2.getTextSize(label,cv2.FONT_HERSHEY_SIMPLEX,0.55,2)
                    cv2.rectangle(frame,(x1,y1-th-10),(x1+tw+8,y1),warna,-1)
                    cv2.putText(frame,label,(x1+4,y1-6),
                               cv2.FONT_HERSHEY_SIMPLEX,0.55,(255,255,255),2)

        # Overlay FPS dan info kamera
        cv2.putText(frame,f"FPS: {fps_avg:.1f}",(10,30),
                   cv2.FONT_HERSHEY_SIMPLEX,0.8,(255,255,0),2)
        cv2.putText(frame,f"Kamera {idx}",(10,60),
                   cv2.FONT_HERSHEY_SIMPLEX,0.6,(200,200,200),1)

        # Encode frame ke JPEG dan simpan ke state
        _, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        with kamera_state['lock']:
            kamera_state['frame'] = buffer.tobytes()

    cap.release()
    kamera_state['aktif']      = False
    kamera_state['frame']      = None
    kamera_state['status_msg'] = 'Kamera dihentikan'
    kamera_state['status_type']= 'info'


# ============================================================
# MJPEG STREAM GENERATOR
# ============================================================
def generate_stream():
    """Generator untuk MJPEG streaming — langsung ke browser tanpa delay."""
    while True:
        with kamera_state['lock']:
            frame = kamera_state.get('frame')

        if frame:
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
        else:
            # Kirim frame placeholder saat kamera mati
            placeholder = np.zeros((480, 640, 3), dtype=np.uint8)
            placeholder[:] = (30, 30, 30)
            cv2.putText(placeholder, "Kamera Mati", (220, 230),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.2, (100,100,100), 2)
            cv2.putText(placeholder, "Klik Mulai Kamera", (190, 270),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (80,80,80), 1)
            _, buf = cv2.imencode('.jpg', placeholder)
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + buf.tobytes() + b'\r\n')

        time.sleep(0.033)  # ~30 FPS cap


# ============================================================
# HTML TEMPLATE
# ============================================================
HTML = """
<!DOCTYPE html>
<html lang="id">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Sistem Presensi</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { font-family: 'Segoe UI', sans-serif; background: #f0f2f5; color: #1a1a2e; }

  .navbar {
    background: linear-gradient(135deg, #1a1a2e, #16213e);
    color: white; padding: 1rem 2rem;
    display: flex; align-items: center; justify-content: space-between;
    box-shadow: 0 2px 10px rgba(0,0,0,0.2);
  }
  .navbar h1 { font-size: 1.3rem; font-weight: 700; }
  .navbar span { font-size: 0.85rem; opacity: 0.7; }
  .navbar-right { display: flex; align-items: center; gap: 1rem; }
  .fps-badge {
    background: rgba(255,255,255,0.15); padding: 4px 12px;
    border-radius: 20px; font-size: 0.8rem; font-weight: 600;
  }

  .container { max-width: 1400px; margin: 0 auto; padding: 1.5rem; }

  .tabs {
    display: flex; gap: 0; margin-bottom: 1.5rem;
    background: white; border-radius: 10px;
    overflow: hidden; box-shadow: 0 2px 8px rgba(0,0,0,0.08);
  }
  .tab-btn {
    flex: 1; padding: 0.85rem; border: none; background: white;
    cursor: pointer; font-size: 0.95rem; font-weight: 500;
    color: #666; transition: all 0.2s; border-bottom: 3px solid transparent;
  }
  .tab-btn.active { color: #1a1a2e; border-bottom-color: #4f46e5; background: #f8f7ff; }
  .tab-btn:hover:not(.active) { background: #f5f5f5; }

  .tab-content { display: none; }
  .tab-content.active { display: block; }

  .grid-2 { display: grid; grid-template-columns: 2fr 1fr; gap: 1.5rem; }

  .card {
    background: white; border-radius: 12px;
    padding: 1.25rem; box-shadow: 0 2px 8px rgba(0,0,0,0.06);
  }
  .card h3 { font-size: 1rem; font-weight: 600; margin-bottom: 1rem; color: #1a1a2e; }

  .video-container {
    position: relative; background: #111; border-radius: 10px; overflow: hidden;
    aspect-ratio: 4/3;
  }
  .video-container img {
    width: 100%; height: 100%; object-fit: cover; display: block;
  }
  .video-overlay {
    position: absolute; bottom: 0; left: 0; right: 0;
    background: linear-gradient(transparent, rgba(0,0,0,0.6));
    padding: 1rem; display: flex; justify-content: space-between; align-items: flex-end;
  }
  .kamera-label {
    color: white; font-size: 0.8rem; font-weight: 600;
    background: rgba(255,255,255,0.2); padding: 3px 10px; border-radius: 10px;
  }

  .btn-group { display: flex; gap: 0.75rem; margin-bottom: 1rem; flex-wrap: wrap; }
  .btn {
    padding: 0.6rem 1.25rem; border: none; border-radius: 8px;
    cursor: pointer; font-size: 0.9rem; font-weight: 600;
    transition: all 0.2s; display: flex; align-items: center; gap: 0.4rem;
  }
  .btn-primary  { background: #4f46e5; color: white; }
  .btn-primary:hover  { background: #3730a3; }
  .btn-danger   { background: #dc3545; color: white; }
  .btn-danger:hover   { background: #b91c1c; }
  .btn-secondary{ background: #6c757d; color: white; }
  .btn-secondary:hover{ background: #495057; }
  .btn-sm { padding: 0.4rem 0.9rem; font-size: 0.82rem; }
  .btn:disabled { opacity: 0.5; cursor: not-allowed; }

  .kamera-selector {
    display: flex; gap: 0.5rem; margin-bottom: 1rem; flex-wrap: wrap;
  }
  .kamera-chip {
    padding: 5px 14px; border-radius: 20px; font-size: 0.82rem;
    font-weight: 600; cursor: pointer; border: 2px solid #e0e0e0;
    background: white; transition: all 0.2s;
  }
  .kamera-chip.active { background: #4f46e5; color: white; border-color: #4f46e5; }
  .kamera-chip:hover:not(.active) { border-color: #4f46e5; color: #4f46e5; }

  .status-bar {
    padding: 0.7rem 1rem; border-radius: 8px; margin-bottom: 1rem;
    font-size: 0.88rem; font-weight: 500; min-height: 42px;
    transition: all 0.3s;
  }
  .status-success { background: #d4edda; border-left: 4px solid #28a745; color: #155724; }
  .status-warning { background: #fff3cd; border-left: 4px solid #ffc107; color: #856404; }
  .status-error   { background: #f8d7da; border-left: 4px solid #dc3545; color: #721c24; }
  .status-info    { background: #e8f4fd; border-left: 4px solid #17a2b8; color: #0c5460; }

  .log-list { max-height: 380px; overflow-y: auto; }
  .log-item {
    padding: 10px 12px; border-bottom: 1px solid #f0f0f0;
    display: flex; justify-content: space-between; align-items: center;
  }
  .log-item:last-child { border-bottom: none; }
  .log-nama { font-weight: 600; font-size: 0.9rem; }
  .log-detail { font-size: 0.78rem; color: #666; margin-top: 2px; }
  .log-badge {
    padding: 3px 10px; border-radius: 12px; font-size: 0.75rem;
    font-weight: 600; white-space: nowrap;
  }
  .badge-success { background: #d4edda; color: #155724; }
  .badge-warning { background: #fff3cd; color: #856404; }

  .param-group { margin-bottom: 1rem; }
  .param-group label { font-size: 0.85rem; font-weight: 600; color: #555; display: block; margin-bottom: 4px; }
  .param-group input[type=range] { width: 100%; accent-color: #4f46e5; }
  .param-value { font-size: 0.8rem; color: #4f46e5; font-weight: 700; }

  .subjek-list { list-style: none; }
  .subjek-list li {
    padding: 6px 0; border-bottom: 1px solid #f5f5f5;
    font-size: 0.85rem; display: flex; gap: 8px;
  }
  .subjek-nim { font-weight: 700; color: #4f46e5; min-width: 90px; }

  .metrics { display: grid; grid-template-columns: repeat(4,1fr); gap: 1rem; margin-bottom: 1.5rem; }
  .metric-card {
    background: white; border-radius: 10px; padding: 1rem;
    text-align: center; box-shadow: 0 2px 8px rgba(0,0,0,0.06);
  }
  .metric-val { font-size: 1.8rem; font-weight: 700; color: #1a1a2e; }
  .metric-lbl { font-size: 0.78rem; color: #888; margin-top: 4px; }

  table { width: 100%; border-collapse: collapse; font-size: 0.88rem; }
  th { background: #f8f9fa; padding: 10px 12px; text-align: left;
       font-weight: 600; color: #555; border-bottom: 2px solid #e0e0e0; }
  td { padding: 10px 12px; border-bottom: 1px solid #f0f0f0; }
  tr:hover td { background: #fafafa; }

  .filter-bar { display: flex; gap: 1rem; margin-bottom: 1.5rem; align-items: center; flex-wrap: wrap; }
  .filter-bar select, .filter-bar input {
    padding: 7px 12px; border: 1px solid #ddd; border-radius: 8px;
    font-size: 0.88rem; background: white;
  }

  .empty-state {
    text-align: center; padding: 3rem; color: #aaa;
  }
  .empty-state div:first-child { font-size: 3rem; margin-bottom: 0.5rem; }

  @media (max-width: 900px) {
    .grid-2 { grid-template-columns: 1fr; }
    .metrics { grid-template-columns: repeat(2,1fr); }
  }
</style>
</head>
<body>

<nav class="navbar">
  <div>
    <h1>📋 Sistem Presensi</h1>
    <span>YOLOv8 + FaceNet512</span>
  </div>
  <div class="navbar-right">
    <span class="fps-badge" id="fps-display">FPS: --</span>
    <span id="status-dot">🔴 Kamera Mati</span>
  </div>
</nav>

<div class="container">

  <!-- TABS -->
  <div class="tabs">
    <button class="tab-btn active" onclick="showTab('presensi')">📹 Presensi Real-time</button>
    <button class="tab-btn" onclick="showTab('rekap')">📊 Rekap Presensi</button>
    <button class="tab-btn" onclick="showTab('pengaturan')">⚙️ Pengaturan</button>
  </div>

  <!-- TAB 1: PRESENSI -->
  <div id="tab-presensi" class="tab-content active">
    <div class="grid-2">

      <!-- Kolom Kiri: Video -->
      <div>
        <div class="card" style="padding:1rem">
          <div class="btn-group">
            <button class="btn btn-primary" id="btn-mulai" onclick="mulaiKamera()">▶️ Mulai Kamera</button>
            <button class="btn btn-danger"  id="btn-stop"  onclick="stopKamera()" disabled>⏹ Stop</button>
            <button class="btn btn-secondary btn-sm" onclick="gantiKamera()">🔄 Ganti Kamera</button>
          </div>

          <!-- Selector kamera -->
          <div class="kamera-selector" id="kamera-selector">
            <!-- diisi JS -->
          </div>

          <!-- Status bar -->
          <div class="status-bar status-info" id="status-bar">
            Pilih kamera dan klik Mulai Kamera untuk memulai presensi.
          </div>

          <!-- Video stream -->
          <div class="video-container">
            <img src="/video_feed" id="video-stream" alt="Kamera">
            <div class="video-overlay">
              <span class="kamera-label" id="kamera-label">Kamera 0</span>
            </div>
          </div>
        </div>
      </div>

      <!-- Kolom Kanan: Log -->
      <div>
        <div class="card" style="height:100%">
          <h3>📝 Log Presensi Hari Ini</h3>
          <div class="log-list" id="log-list">
            <div class="empty-state">
              <div>📋</div>
              <div>Belum ada presensi hari ini</div>
            </div>
          </div>
        </div>
      </div>

    </div>
  </div>

  <!-- TAB 2: REKAP -->
  <div id="tab-rekap" class="tab-content">
    <div class="card">
      <h3>📊 Rekap Presensi</h3>

      <div class="filter-bar">
        <select id="filter-mode" onchange="filterRekap()">
          <option value="hari_ini">Hari Ini</option>
          <option value="semua">Semua Data</option>
          <option value="tanggal">Pilih Tanggal</option>
        </select>
        <input type="date" id="filter-tanggal" style="display:none"
               onchange="filterRekap()" value="">
        <button class="btn btn-primary btn-sm" onclick="filterRekap()">🔄 Refresh</button>
        <button class="btn btn-secondary btn-sm" onclick="downloadCSV()">⬇️ Download CSV</button>
      </div>

      <div class="metrics" id="rekap-metrics" style="display:none">
        <div class="metric-card"><div class="metric-val" id="m-total">0</div><div class="metric-lbl">Total Presensi</div></div>
        <div class="metric-card"><div class="metric-val" id="m-conf">--</div><div class="metric-lbl">Avg Confidence</div></div>
        <div class="metric-card"><div class="metric-val" id="m-fps">--</div><div class="metric-lbl">Avg FPS</div></div>
        <div class="metric-card"><div class="metric-val" id="m-jarak">--</div><div class="metric-lbl">Avg Jarak Euclidean</div></div>
      </div>

      <div id="tabel-rekap">
        <div class="empty-state"><div>📭</div><div>Belum ada data</div></div>
      </div>
    </div>
  </div>

  <!-- TAB 3: PENGATURAN -->
  <div id="tab-pengaturan" class="tab-content">
    <div class="grid-2">
      <div class="card">
        <h3>⚙️ Parameter Deteksi</h3>

        <div class="param-group">
          <label>Threshold Euclidean: <span class="param-value" id="val-threshold">10.0</span></label>
          <input type="range" min="5" max="20" step="0.5" value="10"
                 oninput="updateParam('threshold', this.value)"
                 onchange="simpanParam()">
          <div style="font-size:0.78rem;color:#888;margin-top:4px">
            Semakin kecil = semakin ketat pengenalan wajah
          </div>
        </div>

        <div class="param-group">
          <label>Confidence YOLO: <span class="param-value" id="val-conf">0.50</span></label>
          <input type="range" min="0.3" max="0.9" step="0.05" value="0.5"
                 oninput="updateParam('conf', this.value)"
                 onchange="simpanParam()">
        </div>

        <button class="btn btn-primary" onclick="simpanParam()">💾 Simpan Parameter</button>
      </div>

      <div class="card">
        <h3>👥 Subjek Terdaftar</h3>
        <ul class="subjek-list" id="subjek-list">
          <!-- diisi JS -->
        </ul>
      </div>
    </div>
  </div>

</div>

<script>
// ============================================================
// STATE
// ============================================================
let kameraAktif   = false;
let kameraIndex   = 0;
let kameraList    = [];
let dataRekap     = [];
let autoRefreshId = null;

// ============================================================
// INIT
// ============================================================
window.onload = async () => {
  await loadKameraList();
  await loadSubjek();
  filterRekap();
  // Auto refresh log dan status setiap 2 detik
  autoRefreshId = setInterval(autoRefresh, 2000);
};

async function autoRefresh() {
  await updateStatus();
  if (document.getElementById('tab-rekap').classList.contains('active')) {
    filterRekap();
  }
}

// ============================================================
// KAMERA
// ============================================================
async function loadKameraList() {
  const res  = await fetch('/api/kamera_list');
  const data = await res.json();
  kameraList = data.kamera_list;
  renderKameraSelector();
}

function renderKameraSelector() {
  const container = document.getElementById('kamera-selector');
  const labels    = ['📷 Kamera 0 (Depan)', '📸 Kamera 1 (Belakang)', '🎥 Kamera 2'];
  container.innerHTML = kameraList.map(idx =>
    `<div class="kamera-chip ${idx===kameraIndex?'active':''}"
          onclick="pilihKamera(${idx})" id="chip-${idx}">
      ${labels[idx] || 'Kamera '+idx}
    </div>`
  ).join('');
}

function pilihKamera(idx) {
  if (kameraAktif) {
    if (!confirm('Ganti kamera akan menghentikan kamera saat ini. Lanjutkan?')) return;
    stopKamera();
  }
  kameraIndex = idx;
  document.querySelectorAll('.kamera-chip').forEach(c => c.classList.remove('active'));
  document.getElementById('chip-'+idx)?.classList.add('active');
  document.getElementById('kamera-label').textContent = 'Kamera ' + idx;
}

function gantiKamera() {
  if (kameraList.length < 2) {
    setStatus('Hanya 1 kamera terdeteksi di sistem.', 'warning');
    return;
  }
  const idx = kameraList.indexOf(kameraIndex);
  const next = kameraList[(idx + 1) % kameraList.length];
  pilihKamera(next);
}

async function mulaiKamera() {
  const res  = await fetch('/api/kamera/mulai', {
    method : 'POST',
    headers: {'Content-Type':'application/json'},
    body   : JSON.stringify({index: kameraIndex})
  });
  const data = await res.json();
  if (data.status === 'ok') {
    kameraAktif = true;
    document.getElementById('btn-mulai').disabled = true;
    document.getElementById('btn-stop').disabled  = false;
    document.getElementById('status-dot').textContent = '🟢 Kamera Aktif';
    setStatus(`🟢 Kamera ${kameraIndex} aktif — arahkan wajah ke kamera`, 'success');
  } else {
    setStatus('❌ ' + data.pesan, 'error');
  }
}

async function stopKamera() {
  await fetch('/api/kamera/stop', {method:'POST'});
  kameraAktif = false;
  document.getElementById('btn-mulai').disabled = false;
  document.getElementById('btn-stop').disabled  = true;
  document.getElementById('status-dot').textContent = '🔴 Kamera Mati';
  setStatus('Kamera dihentikan. Klik Mulai Kamera untuk memulai lagi.', 'info');
}

async function updateStatus() {
  try {
    const res  = await fetch('/api/status');
    const data = await res.json();

    document.getElementById('fps-display').textContent = 'FPS: ' + data.fps.toFixed(1);

    if (data.status_msg) {
      setStatus(data.status_msg, data.status_type);
    }

    // Update log
    if (data.log_terbaru && data.log_terbaru.length > 0) {
      renderLog(data.log_terbaru);
    }
  } catch(e) {}
}

function setStatus(msg, type) {
  const el = document.getElementById('status-bar');
  el.className = 'status-bar status-' + (type || 'info');
  el.textContent = msg;
}

function renderLog(logs) {
  const container = document.getElementById('log-list');
  if (!logs || logs.length === 0) {
    container.innerHTML = '<div class="empty-state"><div>📋</div><div>Belum ada presensi hari ini</div></div>';
    return;
  }
  container.innerHTML = logs.map(l => `
    <div class="log-item">
      <div>
        <div class="log-nama">${l.nama}</div>
        <div class="log-detail">${l.nim} · ${l.waktu} · conf: ${l.confidence}</div>
      </div>
      <span class="log-badge ${l.status==='Berhasil'?'badge-success':'badge-warning'}">
        ${l.status}
      </span>
    </div>
  `).join('');
}

// ============================================================
// REKAP
// ============================================================
async function filterRekap() {
  const mode = document.getElementById('filter-mode').value;
  const tgl  = document.getElementById('filter-tanggal');

  if (mode === 'tanggal') {
    tgl.style.display = 'inline-block';
    if (!tgl.value) {
      tgl.value = new Date().toISOString().split('T')[0];
    }
  } else {
    tgl.style.display = 'none';
  }

  const params = mode === 'tanggal' ? `?tanggal=${tgl.value}` :
                 mode === 'hari_ini' ? `?tanggal=${new Date().toISOString().split('T')[0]}` : '';

  const res  = await fetch('/api/rekap' + params);
  dataRekap  = await res.json();
  renderRekap(dataRekap);
}

function renderRekap(data) {
  const metricsEl = document.getElementById('rekap-metrics');
  const tabelEl   = document.getElementById('tabel-rekap');

  if (!data || data.length === 0) {
    metricsEl.style.display = 'none';
    tabelEl.innerHTML = '<div class="empty-state"><div>📭</div><div>Belum ada data presensi</div></div>';
    return;
  }

  metricsEl.style.display = 'grid';
  document.getElementById('m-total').textContent = data.length;
  document.getElementById('m-conf').textContent  =
    (data.reduce((s,r)=>s+r.confidence_score,0)/data.length*100).toFixed(1)+'%';
  document.getElementById('m-fps').textContent   =
    (data.reduce((s,r)=>s+r.fps,0)/data.length).toFixed(1);
  document.getElementById('m-jarak').textContent =
    (data.reduce((s,r)=>s+r.jarak_euclidean,0)/data.length).toFixed(2);

  tabelEl.innerHTML = `
    <div style="overflow-x:auto">
    <table>
      <thead><tr>
        <th>NIM</th><th>Nama</th><th>Tanggal</th>
        <th>Waktu</th><th>Status</th>
        <th>Confidence</th><th>Jarak</th><th>FPS</th>
      </tr></thead>
      <tbody>
        ${data.map(r=>`<tr>
          <td>${r.nim}</td><td>${r.nama}</td><td>${r.tanggal}</td>
          <td>${r.waktu_hadir}</td>
          <td><span style="background:#d4edda;color:#155724;padding:2px 8px;border-radius:10px;font-size:0.78rem">${r.status}</span></td>
          <td>${(r.confidence_score*100).toFixed(1)}%</td>
          <td>${r.jarak_euclidean.toFixed(4)}</td>
          <td>${r.fps.toFixed(1)}</td>
        </tr>`).join('')}
      </tbody>
    </table>
    </div>
  `;
}

function downloadCSV() {
  if (!dataRekap || dataRekap.length === 0) {
    alert('Tidak ada data untuk didownload.'); return;
  }
  const headers = ['NIM','Nama','Tanggal','Waktu Hadir','Status','Confidence','Jarak Euclidean','FPS'];
  const rows    = dataRekap.map(r => [
    r.nim, r.nama, r.tanggal, r.waktu_hadir, r.status,
    (r.confidence_score*100).toFixed(1)+'%',
    r.jarak_euclidean.toFixed(4), r.fps.toFixed(1)
  ]);
  const csv   = [headers, ...rows].map(r=>r.join(',')).join('\n');
  const blob  = new Blob([csv], {type:'text/csv'});
  const url   = URL.createObjectURL(blob);
  const a     = document.createElement('a');
  a.href      = url;
  a.download  = `rekap_presensi_${new Date().toISOString().split('T')[0]}.csv`;
  a.click();
}

// ============================================================
// PENGATURAN
// ============================================================
async function loadSubjek() {
  const res  = await fetch('/api/subjek');
  const data = await res.json();
  document.getElementById('subjek-list').innerHTML =
    data.subjek.map(s => `
      <li>
        <span class="subjek-nim">${s.nim}</span>
        <span>${s.nama}</span>
      </li>
    `).join('') || '<li style="color:#aaa">Tidak ada subjek terdaftar</li>';
}

function updateParam(key, val) {
  const v = parseFloat(val);
  if (key === 'threshold') {
    document.getElementById('val-threshold').textContent = v.toFixed(1);
  } else {
    document.getElementById('val-conf').textContent = v.toFixed(2);
  }
}

async function simpanParam() {
  const threshold = parseFloat(document.querySelector('input[oninput*="threshold"]').value);
  const conf      = parseFloat(document.querySelector('input[oninput*="conf"]').value);
  await fetch('/api/param', {
    method : 'POST',
    headers: {'Content-Type':'application/json'},
    body   : JSON.stringify({threshold, conf})
  });
  alert('✅ Parameter berhasil disimpan!');
}

// ============================================================
// TABS
// ============================================================
function showTab(name) {
  document.querySelectorAll('.tab-content').forEach(t => t.classList.remove('active'));
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  document.getElementById('tab-'+name).classList.add('active');
  event.target.classList.add('active');
  if (name === 'rekap') filterRekap();
}
</script>
</body>
</html>
"""

# ============================================================
# FLASK ROUTES
# ============================================================
@app.route('/')
def index():
    return render_template_string(HTML)


@app.route('/video_feed')
def video_feed():
    return Response(
        generate_stream(),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )


@app.route('/api/kamera/mulai', methods=['POST'])
def api_mulai():
    data  = request.get_json()
    idx   = int(data.get('index', 0))

    if kamera_state['aktif']:
        kamera_state['aktif'] = False
        time.sleep(0.5)

    kamera_state['aktif'] = True
    kamera_state['index'] = idx
    kamera_state['frame'] = None

    t = threading.Thread(target=thread_kamera, daemon=True)
    t.start()

    return jsonify({'status':'ok', 'pesan':f'Kamera {idx} dimulai'})


@app.route('/api/kamera/stop', methods=['POST'])
def api_stop():
    kamera_state['aktif'] = False
    return jsonify({'status':'ok'})


@app.route('/api/status')
def api_status():
    return jsonify({
        'aktif'      : kamera_state['aktif'],
        'fps'        : kamera_state['fps'],
        'status_msg' : kamera_state['status_msg'],
        'status_type': kamera_state['status_type'],
        'log_terbaru': kamera_state['log_terbaru'][:10],
    })


@app.route('/api/rekap')
def api_rekap():
    tanggal = request.args.get('tanggal')
    return jsonify(get_rekap(tanggal))


@app.route('/api/kamera_list')
def api_kamera_list():
    kamera = []
    for i in range(4):
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
        if cap.isOpened():
            ret, _ = cap.read()
            if ret:
                kamera.append(i)
            cap.release()
    return jsonify({'kamera_list': kamera if kamera else [0]})


@app.route('/api/subjek')
def api_subjek():
    subjek = []
    for k in daftar_nim:
        if '_' in k:
            parts = k.split('_', 1)
            subjek.append({'nim': parts[0], 'nama': parts[1]})
        else:
            subjek.append({'nim': k, 'nama': k})
    return jsonify({'subjek': subjek})


@app.route('/api/param', methods=['POST'])
def api_param():
    data = request.get_json()
    kamera_state['threshold'] = float(data.get('threshold', THRESHOLD_EUCLIDEAN))
    kamera_state['conf_yolo'] = float(data.get('conf',      CONFIDENCE_YOLO))
    return jsonify({'status': 'ok'})


# ============================================================
# MAIN
# ============================================================
if __name__ == '__main__':
    init_database()
    print("\n" + "="*50)
    print("🎉 Sistem Presensi siap dijalankan!")
    print("="*50)
    print("🌐 Buka browser: http://localhost:5000")
    print("⏹  Hentikan server: Ctrl+C")
    print("="*50 + "\n")
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)
