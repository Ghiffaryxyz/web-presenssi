"""
============================================================
SISTEM PRESENSI BERBASIS DETEKSI WAJAH
YOLOv8 + FaceNet512 + Streamlit (Local - Windows)
============================================================
Cara menjalankan:
1. Buka terminal di VSCode
2. Aktifkan venv: venv311\Scripts\activate
3. Jalankan: streamlit run app_presensi_local.py
4. Buka browser: http://localhost:8501
============================================================
"""
 
import streamlit as st
import cv2
import numpy as np
import pickle
import sqlite3
import json
import os
import time
from datetime import datetime
from deepface import DeepFace
from ultralytics import YOLO
import pandas as pd
 
# ============================================================
# KONFIGURASI PATH
# ============================================================
BASE_DIR       = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH     = os.path.join(BASE_DIR, 'model', 'yolov8_best.pt')
EMBEDDING_PATH = os.path.join(BASE_DIR, 'model', 'database_embedding.pkl')
NIM_PATH       = os.path.join(BASE_DIR, 'model', 'daftar_nim.json')
DB_PATH        = os.path.join(BASE_DIR, 'data', 'presensi.db')
# ============================================================
 
THRESHOLD_EUCLIDEAN = 10.0
CONFIDENCE_YOLO     = 0.5
COOLDOWN_DETIK      = 5
 
os.makedirs(os.path.join(BASE_DIR, 'model'), exist_ok=True)
os.makedirs(os.path.join(BASE_DIR, 'data'),  exist_ok=True)
 
st.set_page_config(
    page_title="Sistem Presensi",
    page_icon="📋",
    layout="wide",
    initial_sidebar_state="expanded"
)
 
st.markdown("""
<style>
    .main-title {
        font-size: 2rem; font-weight: 700;
        color: #1a1a2e; text-align: center;
        padding: 1rem 0 0.5rem;
    }
    .subtitle {
        text-align: center; color: #666;
        margin-bottom: 2rem; font-size: 0.95rem;
    }
    .status-box {
        padding: 0.75rem 1rem; border-radius: 8px;
        margin: 0.4rem 0; font-weight: 500; font-size: 0.9rem;
    }
    .status-success { background:#d4edda; border-left:4px solid #28a745; color:#155724; }
    .status-warning { background:#fff3cd; border-left:4px solid #ffc107; color:#856404; }
    .metric-card {
        background:white; border:1px solid #e0e0e0;
        border-radius:10px; padding:1rem; text-align:center; margin-bottom:0.5rem;
    }
    .metric-value { font-size:1.8rem; font-weight:700; color:#1a1a2e; }
    .metric-label { font-size:0.8rem; color:#666; margin-top:0.2rem; }
    .kamera-badge {
        display:inline-block; padding:4px 12px;
        border-radius:20px; font-size:0.8rem; font-weight:600; margin-bottom:8px;
    }
    .kamera-aktif { background:#d4edda; color:#155724; }
    .kamera-mati  { background:#f8d7da; color:#721c24; }
    div[data-testid="stButton"] button {
        border-radius: 8px; font-weight: 500;
    }
</style>
""", unsafe_allow_html=True)
 
 
# ============================================================
# DETEKSI KAMERA TERSEDIA
# ============================================================
@st.cache_resource
def deteksi_kamera_tersedia():
    kamera = []
    for i in range(6):
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
        if cap.isOpened():
            ret, _ = cap.read()
            if ret:
                kamera.append(i)
            cap.release()
    return kamera if kamera else [0]
 
 
# ============================================================
# DATABASE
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
 
 
def get_rekap_presensi(tanggal=None):
    conn = sqlite3.connect(DB_PATH)
    q    = ("SELECT * FROM presensi WHERE tanggal=? ORDER BY waktu_hadir DESC"
            if tanggal else
            "SELECT * FROM presensi ORDER BY tanggal DESC, waktu_hadir DESC")
    df   = pd.read_sql_query(q, conn, params=(tanggal,) if tanggal else None)
    conn.close()
    return df
 
 
# ============================================================
# LOAD MODEL
# ============================================================
@st.cache_resource
def load_model():
    try:
        return YOLO(MODEL_PATH), True
    except Exception as e:
        return None, str(e)
 
 
@st.cache_resource
def load_database():
    try:
        with open(EMBEDDING_PATH, 'rb') as f:
            db = pickle.load(f)
        with open(NIM_PATH, 'r') as f:
            nim_list = json.load(f)
        return db, nim_list, True
    except Exception as e:
        return None, None, str(e)
 
 
# ============================================================
# PENGENALAN WAJAH
# ============================================================
def kenali_wajah(img_crop, database, threshold):
    try:
        result   = DeepFace.represent(
            img_path=img_crop, model_name='Facenet512',
            enforce_detection=False, detector_backend='skip'
        )
        emb_test = np.array(result[0]['embedding'])
    except Exception:
        return None, None, float('inf'), 0.0, False
 
    jarak_min, nim_terbaik = float('inf'), None
    for nim_key, embeddings in database.items():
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
 
 
def proses_frame(frame, model, database, threshold, conf_yolo, fps_avg):
    deteksi = []
    for result in model(frame, conf=conf_yolo, verbose=False):
        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            pad  = 10
            crop = frame[max(0,y1-pad):min(frame.shape[0],y2+pad),
                         max(0,x1-pad):min(frame.shape[1],x2+pad)]
            if crop.size == 0:
                continue
 
            nim, nama, jarak, confidence, dikenali = kenali_wajah(crop, database, threshold)
 
            warna = (0,200,0) if dikenali else (0,0,200)
            label = f"{nama} ({confidence*100:.0f}%)" if dikenali else "Tidak dikenal"
 
            if dikenali:
                deteksi.append({
                    'nim':nim,'nama':nama,'jarak':jarak,
                    'confidence':confidence,'fps':fps_avg,
                    'timestamp':datetime.now().strftime("%H:%M:%S")
                })
 
            cv2.rectangle(frame,(x1,y1),(x2,y2),warna,2)
            (tw,th),_ = cv2.getTextSize(label,cv2.FONT_HERSHEY_SIMPLEX,0.55,2)
            cv2.rectangle(frame,(x1,y1-th-10),(x1+tw+8,y1),warna,-1)
            cv2.putText(frame,label,(x1+4,y1-6),cv2.FONT_HERSHEY_SIMPLEX,0.55,(255,255,255),2)
 
    cv2.putText(frame,f"FPS: {fps_avg:.1f}",(10,30),cv2.FONT_HERSHEY_SIMPLEX,0.8,(255,255,0),2)
    return frame, deteksi
 
 
# ============================================================
# LOOP KAMERA — dipanggil langsung tanpa rerun
# ============================================================
def jalankan_kamera(model, database, threshold, conf, kamera_idx,
                    frame_ph, status_ph, log_ph, stop_ph):
    """Membuka kamera dan menjalankan loop deteksi secara langsung."""
 
    # Coba buka kamera
    cap = cv2.VideoCapture(kamera_idx, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(kamera_idx)
    if not cap.isOpened():
        status_ph.error(
            f"❌ Kamera {kamera_idx} tidak dapat dibuka. "
            f"Pastikan tidak dipakai aplikasi lain."
        )
        st.session_state.kamera_aktif = False
        return
 
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
 
    # Tombol stop di dalam loop — menggunakan placeholder
    with stop_ph:
        stop_ditekan = st.button("⏹ Stop Kamera", key="stop_dalam_loop",
                                  use_container_width=True, type="primary")
 
    fps_history    = []
    last_time      = time.time()
    cooldown_dict  = st.session_state.get('cooldown_dict', {})
 
    while st.session_state.kamera_aktif:
        ret, frame = cap.read()
        if not ret or frame is None:
            status_ph.warning("⚠️ Frame tidak terbaca.")
            break
 
        # Hitung FPS
        now = time.time()
        fps = 1.0 / max(now - last_time, 1e-6)
        fps_history.append(fps)
        if len(fps_history) > 30:
            fps_history.pop(0)
        fps_avg   = sum(fps_history) / len(fps_history)
        last_time = now
 
        # Proses frame
        frame_hasil, deteksi_list = proses_frame(
            frame, model, database, threshold, conf, fps_avg
        )
 
        # Tampilkan frame
        frame_rgb = cv2.cvtColor(frame_hasil, cv2.COLOR_BGR2RGB)
        frame_ph.image(frame_rgb, channels="RGB", use_container_width=True)
 
        # Proses deteksi → catat presensi
        for det in deteksi_list:
            last_det = cooldown_dict.get(det['nim'], 0)
            if now - last_det > COOLDOWN_DETIK:
                cooldown_dict[det['nim']] = now
                berhasil, pesan = catat_presensi(
                    det['nim'], det['nama'],
                    det['confidence'], det['jarak'],
                    det['fps'], kamera_idx
                )
                if berhasil:
                    status_ph.markdown(
                        f'<div class="status-box status-success">'
                        f'✅ <b>{det["nama"]}</b> presensi berhasil pukul {pesan}'
                        f'</div>', unsafe_allow_html=True
                    )
                else:
                    status_ph.markdown(
                        f'<div class="status-box status-warning">'
                        f'⚠️ <b>{det["nama"]}</b> — {pesan}'
                        f'</div>', unsafe_allow_html=True
                    )
 
        # Update log
        df_hari = get_rekap_presensi(datetime.now().strftime("%Y-%m-%d"))
        if not df_hari.empty:
            log_html = "".join([
                f'<div style="padding:8px 12px;border-bottom:1px solid #eee;font-size:0.85rem;">'
                f'<b>{r["nama"]}</b><br>'
                f'<span style="color:#666">{r["waktu_hadir"]} · '
                f'conf:{r["confidence_score"]*100:.0f}% · FPS:{r["fps"]:.1f}</span></div>'
                for _, r in df_hari.iterrows()
            ])
            log_ph.markdown(
                f'<div style="border:1px solid #e0e0e0;border-radius:8px;'
                f'max-height:380px;overflow-y:auto;">{log_html}</div>',
                unsafe_allow_html=True
            )
        else:
            log_ph.info("Belum ada presensi hari ini.")
 
        st.session_state.cooldown_dict = cooldown_dict
 
        # Cek tombol stop (Streamlit cek via session state)
        if st.session_state.get('_stop_kamera', False):
            st.session_state._stop_kamera = False
            break
 
    cap.release()
    cv2.destroyAllWindows()
    st.session_state.kamera_aktif = False
 
 
# ============================================================
# MAIN
# ============================================================
def main():
    init_database()
 
    model_yolo, status_model     = load_model()
    database, daftar_nim, status_db = load_database()
    kamera_list                  = deteksi_kamera_tersedia()
 
    # Session state
    defaults = {
        'kamera_aktif'  : False,
        'kamera_index'  : kamera_list[0],
        'cooldown_dict' : {},
        '_stop_kamera'  : False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v
 
    # Header
    st.markdown('<div class="main-title">📋 Sistem Presensi</div>', unsafe_allow_html=True)
    st.markdown('<div class="subtitle">Deteksi Wajah Real-time · YOLOv8 + FaceNet512</div>',
                unsafe_allow_html=True)
 
    # ---- SIDEBAR ----
    with st.sidebar:
        st.markdown("### ⚙️ Status Sistem")
        st.success("✅ Model YOLO aktif") if status_model is True else st.error(f"❌ {status_model}")
        st.success(f"✅ Database: {len(daftar_nim)} subjek") if status_db is True else st.error(f"❌ {status_db}")
 
        st.markdown("---")
        st.markdown("### 📷 Pilih Kamera")
 
        label_map = {
            0: "🔵 Kamera 0 — Depan (Bawaan Laptop)",
            1: "🟢 Kamera 1 — Belakang / Eksternal",
            2: "🟡 Kamera 2 — Tambahan",
        }
 
        kamera_dipilih = st.radio(
            "Sumber kamera:",
            options=kamera_list,
            format_func=lambda x: label_map.get(x, f"Kamera {x}"),
            index=kamera_list.index(st.session_state.kamera_index)
                  if st.session_state.kamera_index in kamera_list else 0
        )
 
        # Ganti kamera → stop dulu jika aktif
        if kamera_dipilih != st.session_state.kamera_index:
            st.session_state.kamera_index = kamera_dipilih
            st.session_state.kamera_aktif = False
 
        badge_cls = "kamera-aktif" if st.session_state.kamera_aktif else "kamera-mati"
        badge_txt = (f"🟢 Kamera {st.session_state.kamera_index} Aktif"
                     if st.session_state.kamera_aktif else "🔴 Kamera Mati")
        st.markdown(f'<div class="kamera-badge {badge_cls}">{badge_txt}</div>',
                    unsafe_allow_html=True)
 
        if st.button("🔍 Scan Ulang Kamera", use_container_width=True):
            st.cache_resource.clear()
            st.rerun()
 
        st.markdown("---")
        st.markdown("### 👥 Subjek Terdaftar")
        if daftar_nim:
            for k in daftar_nim:
                parts = k.split('_',1) if '_' in k else [k, k]
                st.markdown(f"- **{parts[0]}** {parts[1]}")
 
        st.markdown("---")
        st.markdown("### ⚙️ Parameter")
        threshold_val = st.slider("Threshold Euclidean", 5.0, 20.0, THRESHOLD_EUCLIDEAN, 0.5)
        conf_val      = st.slider("Confidence YOLO", 0.3, 0.9, CONFIDENCE_YOLO, 0.05)
 
    # ---- TAB ----
    tab1, tab2, tab3 = st.tabs(["📹 Presensi Real-time", "📊 Rekap Presensi", "ℹ️ Panduan"])
 
    with tab1:
        if status_model is not True or status_db is not True:
            st.error("Sistem tidak dapat dijalankan. Periksa path model di folder model/.")
            return
 
        col1, col2 = st.columns([2, 1])
 
        with col1:
            st.markdown("#### 📷 Kamera Real-time")
 
            # Tombol kontrol — langsung di atas frame
            bc1, bc2, bc3 = st.columns(3)
            with bc1:
                mulai_ditekan = st.button(
                    "▶️ Mulai Kamera",
                    use_container_width=True,
                    disabled=st.session_state.kamera_aktif,
                    type="primary"
                )
            with bc2:
                stop_placeholder = st.empty()   # placeholder untuk tombol Stop
            with bc3:
                # Ganti kamera cepat (toggle)
                if len(kamera_list) > 1:
                    idx_skrg    = kamera_list.index(st.session_state.kamera_index) \
                                  if st.session_state.kamera_index in kamera_list else 0
                    idx_next    = (idx_skrg + 1) % len(kamera_list)
                    if st.button(f"🔄 Ganti ke Kamera {kamera_list[idx_next]}",
                                 use_container_width=True):
                        st.session_state.kamera_index = kamera_list[idx_next]
                        st.session_state.kamera_aktif = False
                        st.rerun()
 
            frame_placeholder  = st.empty()
            status_placeholder = st.empty()
 
        with col2:
            st.markdown("#### 📝 Log Deteksi")
            log_placeholder = st.empty()
 
        # ---- Mulai kamera LANGSUNG tanpa rerun ----
        if mulai_ditekan and not st.session_state.kamera_aktif:
            st.session_state.kamera_aktif = True
 
        if st.session_state.kamera_aktif:
            status_placeholder.markdown(
                f'<div class="status-box status-success">'
                f'🟢 Membuka Kamera {st.session_state.kamera_index}... '
                f'arahkan wajah ke kamera</div>',
                unsafe_allow_html=True
            )
            # Jalankan loop kamera langsung — kamera langsung muncul tanpa rerun
            jalankan_kamera(
                model     = model_yolo,
                database  = database,
                threshold = threshold_val,
                conf      = conf_val,
                kamera_idx= st.session_state.kamera_index,
                frame_ph  = frame_placeholder,
                status_ph = status_placeholder,
                log_ph    = log_placeholder,
                stop_ph   = stop_placeholder,
            )
            # Setelah loop selesai
            frame_placeholder.info(
                f"Kamera {st.session_state.kamera_index} dihentikan. "
                f"Klik ▶️ Mulai untuk memulai lagi."
            )
        else:
            # Tampilan saat kamera mati
            frame_placeholder.markdown(
                f'<div style="background:#f8f9fa;border:2px dashed #dee2e6;'
                f'border-radius:12px;padding:60px;text-align:center;color:#6c757d;">'
                f'<div style="font-size:3rem">📷</div>'
                f'<div style="font-size:1.1rem;margin-top:1rem;font-weight:500">'
                f'Klik <b>▶️ Mulai Kamera</b> untuk memulai deteksi</div>'
                f'<div style="font-size:0.85rem;margin-top:0.5rem">'
                f'Kamera yang dipilih: Kamera {st.session_state.kamera_index}</div>'
                f'</div>',
                unsafe_allow_html=True
            )
            df_hari = get_rekap_presensi(datetime.now().strftime("%Y-%m-%d"))
            if not df_hari.empty:
                log_html = "".join([
                    f'<div style="padding:8px 12px;border-bottom:1px solid #eee;font-size:0.85rem;">'
                    f'<b>{r["nama"]}</b><br>'
                    f'<span style="color:#666">{r["waktu_hadir"]} · '
                    f'conf:{r["confidence_score"]*100:.0f}% · FPS:{r["fps"]:.1f}</span></div>'
                    for _, r in df_hari.iterrows()
                ])
                log_placeholder.markdown(
                    f'<div style="border:1px solid #e0e0e0;border-radius:8px;'
                    f'max-height:380px;overflow-y:auto;">{log_html}</div>',
                    unsafe_allow_html=True
                )
            else:
                log_placeholder.info("Belum ada presensi hari ini.")
 
    # ---- TAB 2: REKAP ----
    with tab2:
        st.markdown("#### 📊 Rekap Presensi")
        f1, f2 = st.columns([1,3])
        with f1:
            mode = st.selectbox("Filter",["Hari ini","Semua data","Pilih tanggal"])
        with f2:
            if mode == "Pilih tanggal":
                tgl = st.date_input("Tanggal")
                df  = get_rekap_presensi(str(tgl))
            elif mode == "Hari ini":
                df  = get_rekap_presensi(datetime.now().strftime("%Y-%m-%d"))
            else:
                df  = get_rekap_presensi()
 
        if not df.empty:
            m1,m2,m3,m4 = st.columns(4)
            for col, (val, lbl) in zip(
                [m1,m2,m3,m4],
                [(len(df),"Total Presensi"),
                 (f"{df['confidence_score'].mean()*100:.1f}%","Avg Confidence"),
                 (f"{df['fps'].mean():.1f}","Avg FPS"),
                 (f"{df['jarak_euclidean'].mean():.2f}","Avg Jarak Euclidean")]
            ):
                with col:
                    st.markdown(
                        f'<div class="metric-card"><div class="metric-value">{val}</div>'
                        f'<div class="metric-label">{lbl}</div></div>',
                        unsafe_allow_html=True
                    )
 
            st.markdown("<br>", unsafe_allow_html=True)
            df_t = df[['nim','nama','tanggal','waktu_hadir',
                       'status','confidence_score','jarak_euclidean','fps']].copy()
            df_t.columns = ['NIM','Nama','Tanggal','Waktu','Status','Confidence','Jarak','FPS']
            df_t['Confidence'] = df_t['Confidence'].apply(lambda x: f"{x*100:.1f}%")
            df_t['Jarak']      = df_t['Jarak'].apply(lambda x: f"{x:.4f}")
            df_t['FPS']        = df_t['FPS'].apply(lambda x: f"{x:.1f}")
            st.dataframe(df_t, use_container_width=True, hide_index=True)
 
            csv = df_t.to_csv(index=False).encode('utf-8')
            st.download_button("⬇️ Download CSV", csv,
                f"rekap_{datetime.now().strftime('%Y%m%d')}.csv",
                "text/csv", use_container_width=True)
        else:
            st.info("Belum ada data presensi.")
 
    # ---- TAB 3: PANDUAN ----
    with tab3:
        st.markdown("""
        #### ℹ️ Panduan Penggunaan
 
        **Cara presensi:**
        1. Pilih kamera di sidebar *(Kamera 0 = bawaan laptop, Kamera 1 = eksternal)*
        2. Klik **▶️ Mulai Kamera** — kamera langsung terbuka tanpa delay
        3. Arahkan wajah ke kamera pada jarak **0,3–1,5 m**
        4. Kotak **hijau** = wajah dikenali ✅ | Kotak **merah** = tidak dikenal ❌
        5. Presensi dicatat otomatis — setiap orang hanya 1x per hari
        6. Klik **⏹ Stop Kamera** untuk menghentikan
 
        **Ganti kamera:**
        - Tombol **🔄 Ganti ke Kamera X** — toggle cepat antar kamera
        - Radio button di sidebar — pilih kamera spesifik
 
        **Kamera tidak muncul?**
        - Tutup aplikasi lain yang memakai kamera (Zoom, Teams, Camera)
        - Klik **🔍 Scan Ulang Kamera** di sidebar
        - Coba ganti ke index kamera lain
        """)
 
        st.markdown("---")
        st.info(f"Kamera terdeteksi: {kamera_list} | "
                f"Aktif: Kamera {st.session_state.kamera_index}")
 
 
if __name__ == "__main__":
    main()