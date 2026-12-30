"""FaceSense Studio (v3.0) — High-Accuracy Face Tracking & Recognition Desktop App."""

import ctypes
import shutil
import threading
import time
import tkinter as tk
import tkinter.font as tkfont
import urllib.request
from collections import defaultdict, deque
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox

import cv2
import numpy as np

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
MODEL_DIR = BASE_DIR / "model"
EMBEDDINGS_PATH = MODEL_DIR / "embeddings.npz"

YUNET_PATH = MODEL_DIR / "face_detection_yunet_2023mar.onnx"
SFACE_PATH = MODEL_DIR / "face_recognition_sface_2021dec.onnx"

YUNET_URL = (
    "https://huggingface.co/opencv/face_detection_yunet/resolve/main/"
    "face_detection_yunet_2023mar.onnx"
)
SFACE_URL = (
    "https://huggingface.co/opencv/opencv_zoo/resolve/main/models/"
    "face_recognition_sface/face_recognition_sface_2021dec.onnx"
)

# ── Design System (Dark Obsidian Studio) ───────────────────────────────────────
C_BG = "#0E1015"
C_CARD = "#161A22"
C_BORDER = "#242A36"
C_INPUT = "#1D222D"
C_HOVER = "#262C3A"
C_TEXT = "#F8FAFC"
C_MUTED = "#94A3B8"
C_EMERALD = "#10B981"
C_EMERALD_DARK = "#064E3B"
C_AMBER = "#F59E0B"
C_AMBER_BG = "#261E0B"
C_CORAL = "#EF4444"
C_CORAL_DARK = "#450A0A"
C_SLATE_BTN = "#252B37"

WINDOW_W = 1920
WINDOW_H = 1080
PREVIEW_W = 1360
PREVIEW_H = 765
THUMB_W = 136
THUMB_H = 92

# ── Recognition Settings ───────────────────────────────────────────────────────
DEFAULT_COSINE_THRESHOLD = 0.50
L2_MAX_DISTANCE = 1.00
MIN_MARGIN = 0.08
DETECT_THRESHOLD = 0.88
MIN_FACE_SIZE = 50
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def resolve_font_family(root: tk.Tk) -> str:
    """Use Bricolage Grotesque when installed, otherwise fall back cleanly."""
    try:
        available = {f.lower(): f for f in tkfont.families(root)}
        for candidate in ("bricolage grotesque", "segoe ui", "sf pro display", "arial"):
            if candidate in available:
                return available[candidate]
    except Exception:
        pass
    return "Segoe UI"


def download_if_missing(url: str, dest: Path, label: str, status_cb=None):
    """Download an ONNX model file once if it is not already in model/."""
    if dest.exists() and dest.stat().st_size > 100_000:
        return
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    if status_cb:
        status_cb(f"Downloading {label} model (one-time setup)...")
    try:
        urllib.request.urlretrieve(url, str(dest))
    except Exception as exc:
        if dest.exists():
            dest.unlink()
        raise RuntimeError(
            f"Could not download {label} model.\n"
            f"Check your internet connection or place the file at:\n{dest}\n\n{exc}"
        ) from exc


def load_models(status_cb=None):
    """Download (if needed) and load YuNet detector and SFace recognizer."""
    download_if_missing(YUNET_URL, YUNET_PATH, "YuNet face detector", status_cb)
    download_if_missing(SFACE_URL, SFACE_PATH, "SFace face recognizer", status_cb)

    detector = cv2.FaceDetectorYN.create(
        model=str(YUNET_PATH),
        config="",
        input_size=(320, 320),
        score_threshold=DETECT_THRESHOLD,
        nms_threshold=0.3,
        top_k=5000,
    )
    recognizer = cv2.FaceRecognizerSF.create(
        model=str(SFACE_PATH),
        config="",
    )
    return detector, recognizer


def detect_faces(frame, detector):
    """Detect clear faces in a BGR frame using YuNet."""
    h, w = frame.shape[:2]
    detector.setInputSize((w, h))
    _, faces = detector.detect(frame)
    if faces is None:
        return np.empty((0, 15), dtype=np.float32)
    filtered = [r for r in faces if r[2] >= MIN_FACE_SIZE and r[3] >= MIN_FACE_SIZE]
    if not filtered:
        return np.empty((0, 15), dtype=np.float32)
    return np.array(filtered, dtype=np.float32)


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vec)
    return vec / norm if norm > 0 else vec


def extract_embedding(frame, face_row, recognizer) -> np.ndarray:
    aligned = recognizer.alignCrop(frame, face_row)
    feat = recognizer.feature(aligned).flatten().astype(np.float32)
    return l2_normalize(feat)


def build_person_profiles(embeddings: np.ndarray, names: np.ndarray):
    """Group photo embeddings by person and compute each person's centroid."""
    grouped = defaultdict(list)
    for emb, name in zip(embeddings, names):
        grouped[str(name)].append(l2_normalize(emb.astype(np.float32)))

    profiles = {}
    for person, embs in grouped.items():
        mat = np.stack(embs, axis=0)
        centroid = l2_normalize(mat.mean(axis=0))
        profiles[person] = {
            "embs": mat,
            "centroid": centroid,
            "count": len(embs),
        }
    return profiles


def draw_corner_box(frame, face_row, label, color_bgr):
    """Draw a modern corner-bracket bounding box and floating pill label."""
    x, y, w, h = [int(v) for v in face_row[:4]]
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(frame.shape[1] - 1, x + w), min(frame.shape[0] - 1, y + h)

    # Subtle thin outer box
    cv2.rectangle(frame, (x1, y1), (x2, y2), color_bgr, 1, cv2.LINE_AA)

    # Bold corner brackets
    corner = max(14, min(28, int(min(w, h) * 0.22)))
    t = 3
    cv2.line(frame, (x1, y1), (x1 + corner, y1), color_bgr, t, cv2.LINE_AA)
    cv2.line(frame, (x1, y1), (x1, y1 + corner), color_bgr, t, cv2.LINE_AA)
    cv2.line(frame, (x2, y1), (x2 - corner, y1), color_bgr, t, cv2.LINE_AA)
    cv2.line(frame, (x2, y1), (x2, y1 + corner), color_bgr, t, cv2.LINE_AA)
    cv2.line(frame, (x1, y2), (x1 + corner, y2), color_bgr, t, cv2.LINE_AA)
    cv2.line(frame, (x1, y2), (x1, y2 - corner), color_bgr, t, cv2.LINE_AA)
    cv2.line(frame, (x2, y2), (x2 - corner, y2), color_bgr, t, cv2.LINE_AA)
    cv2.line(frame, (x2, y2), (x2, y2 - corner), color_bgr, t, cv2.LINE_AA)

    # Floating pill label
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.62
    thick = 2
    (tw, th), _ = cv2.getTextSize(label, font, scale, thick)
    top = max(y1 - th - 16, 4)
    left = max(x1, 4)
    right = min(left + tw + 18, frame.shape[1] - 4)
    cv2.rectangle(frame, (left, top), (right, top + th + 12), color_bgr, -1)
    cv2.putText(
        frame, label, (left + 9, top + th + 5), font, scale, (255, 255, 255), thick, cv2.LINE_AA
    )


def frame_to_photoimage(bgr_frame, width: int, height: int) -> tk.PhotoImage:
    """Convert an OpenCV BGR frame to Tkinter PhotoImage via fast PPM (no Pillow)."""
    resized = cv2.resize(bgr_frame, (width, height), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".ppm", resized)
    if not ok:
        raise RuntimeError("Failed to encode frame for display.")
    return tk.PhotoImage(data=buf.tobytes())


def get_next_photo_index(person_dir: Path) -> int:
    existing = [p for p in person_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS]
    return len(existing) + 1


class FaceSenseStudioApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.font_family = resolve_font_family(root)
        self.root.title("FaceSense Studio — Face Tracking & Recognition")
        self.root.configure(bg=C_BG)
        self.root.geometry(f"{WINDOW_W}x{WINDOW_H}+0+0")
        self.root.minsize(1280, 720)
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

        # ML state
        self.detector = None
        self.recognizer = None
        self.known_embeddings = None
        self.known_names = None
        self.person_profiles = {}
        self.models_ready = False

        # Camera & UI state
        self.cap = None
        self.screen = "live"   # "live" | "capture"
        self.mode = "idle"     # "idle" | "live" | "capture"
        self.after_id = None
        self.current_photo = None
        self.capture_person_name = ""
        self.capture_person_dir = None
        self.capture_count = 0
        self.last_clean_frame = None
        self.last_target_face = None
        self.flash_until = 0.0
        self.thumb_photos = []
        self.thumb_paths = deque(maxlen=6)
        self.event_log = deque(maxlen=4)
        self.last_log_time = {}
        self.threshold_var = tk.DoubleVar(value=DEFAULT_COSINE_THRESHOLD)
        self.name_var = tk.StringVar()

        self._build_ui()
        self.root.bind("<space>", self._on_space_key)
        self.root.bind("<Escape>", lambda e: self.stop_camera())

        # Load models asynchronously so the UI opens immediately
        threading.Thread(target=self._init_models, daemon=True).start()

    # ── UI Helpers ─────────────────────────────────────────────────────────────
    def _font(self, size: int, weight: str = "normal"):
        return (self.font_family, size, weight)

    def _make_card(self, parent, padx=14, pady=12):
        card = tk.Frame(
            parent,
            bg=C_CARD,
            highlightbackground=C_BORDER,
            highlightthickness=1,
            padx=padx,
            pady=pady,
        )
        return card

    def _make_button(self, parent, text, command, bg, fg=C_TEXT, hover_bg=None, border=None, state="normal"):
        btn = tk.Button(
            parent,
            text=text,
            command=command,
            bg=bg,
            fg=fg,
            activebackground=hover_bg or bg,
            activeforeground=fg,
            disabledforeground="#64748B",
            font=self._font(10, "bold"),
            relief="flat",
            bd=0,
            cursor="hand2",
            padx=12,
            pady=8,
            state=state,
            highlightbackground=border or bg,
            highlightthickness=1 if border else 0,
        )
        if hover_bg:
            btn.bind("<Enter>", lambda e: btn.cget("state") == "normal" and btn.config(bg=hover_bg))
            btn.bind("<Leave>", lambda e: btn.cget("state") == "normal" and btn.config(bg=bg))
        return btn

    def _add_log(self, msg: str, key: str = None, cooldown: float = 2.5):
        now = time.time()
        if key:
            prev = self.last_log_time.get(key, 0.0)
            if now - prev < cooldown:
                return
            self.last_log_time[key] = now
        stamp = datetime.now().strftime("%H:%M:%S")
        self.event_log.appendleft(f"{stamp}  ·  {msg}")
        if hasattr(self, "log_box"):
            self._refresh_log_box()

    # ── Layout Build ───────────────────────────────────────────────────────────
    def _build_ui(self):
        # 1. Disclaimer Banner
        self.disclaimer_bar = tk.Frame(
            self.root,
            bg=C_AMBER_BG,
            highlightbackground="#5B420F",
            highlightthickness=1,
            padx=14,
            pady=7,
        )
        self.disclaimer_bar.pack(fill="x", padx=16, pady=(12, 6))
        tk.Label(
            self.disclaimer_bar,
            text="⚠  Recognition accuracy depends on the pictures you provide. "
                 "Add clear photos across varied lighting, angles, and distances.",
            bg=C_AMBER_BG,
            fg="#FCD34D",
            font=self._font(9, "bold"),
        ).pack(side="left")
        tk.Button(
            self.disclaimer_bar,
            text="✕",
            command=self.disclaimer_bar.pack_forget,
            bg=C_AMBER_BG,
            fg="#FCD34D",
            activebackground=C_AMBER_BG,
            activeforeground=C_TEXT,
            font=self._font(9, "bold"),
            relief="flat",
            bd=0,
            cursor="hand2",
        ).pack(side="right")

        # 2. Header Bar
        header = tk.Frame(self.root, bg=C_BG, padx=16, pady=6)
        header.pack(fill="x")

        title_wrap = tk.Frame(header, bg=C_BG)
        title_wrap.pack(side="left")
        tk.Label(
            title_wrap,
            text="◈  FaceSense Studio",
            bg=C_BG,
            fg=C_TEXT,
            font=self._font(16, "bold"),
        ).pack(side="left")

        self.status_pill = tk.Label(
            title_wrap,
            text="●  Loading models…",
            bg=C_CARD,
            fg=C_AMBER,
            font=self._font(9, "bold"),
            padx=10,
            pady=4,
            highlightbackground=C_BORDER,
            highlightthickness=1,
        )
        self.status_pill.pack(side="left", padx=(12, 0))

        # Right side mode tabs + Quit
        nav_wrap = tk.Frame(header, bg=C_BG)
        nav_wrap.pack(side="right")

        self.tab_live_btn = self._make_button(
            nav_wrap,
            "Live Recognition",
            lambda: self.switch_screen("live"),
            bg=C_EMERALD,
            fg="#052E16",
            hover_bg="#34D399",
        )
        self.tab_live_btn.pack(side="left", padx=4)

        self.tab_capture_btn = self._make_button(
            nav_wrap,
            "Capture & Train",
            lambda: self.switch_screen("capture"),
            bg=C_CARD,
            fg=C_TEXT,
            hover_bg=C_HOVER,
            border=C_BORDER,
        )
        self.tab_capture_btn.pack(side="left", padx=4)

        self._make_button(
            nav_wrap,
            "Quit",
            self.on_close,
            bg=C_CORAL_DARK,
            fg="#FCA5A5",
            hover_bg=C_CORAL,
            border="#7F1D1D",
        ).pack(side="left", padx=(10, 0))

        # 3. Main 70 / 30 Content Grid
        main = tk.Frame(self.root, bg=C_BG, padx=16, pady=8)
        main.pack(fill="both", expand=True)

        # Left column: Video preview + Capture filmstrip
        self.left_col = tk.Frame(main, bg=C_BG)
        self.left_col.pack(side="left", fill="both", expand=True, padx=(0, 12))

        video_card = self._make_card(self.left_col, padx=8, pady=8)
        video_card.pack(fill="x")

        self.video_frame = tk.Frame(video_card, bg="#090B0E", width=PREVIEW_W, height=PREVIEW_H)
        self.video_frame.pack()
        self.video_frame.pack_propagate(False)

        self.video_label = tk.Label(
            self.video_frame,
            bg="#090B0E",
            fg=C_MUTED,
            text="Loading YuNet & SFace models…\n(One-time automatic download on first run)",
            font=self._font(12),
            justify="center",
        )
        self.video_label.pack(fill="both", expand=True)

        # Filmstrip card (shown in Capture & Train mode)
        self.filmstrip_card = self._make_card(self.left_col, padx=12, pady=10)
        fs_header = tk.Frame(self.filmstrip_card, bg=C_CARD)
        fs_header.pack(fill="x", pady=(0, 6))
        self.filmstrip_title = tk.Label(
            fs_header,
            text="Captured Photos (0)",
            bg=C_CARD,
            fg=C_TEXT,
            font=self._font(10, "bold"),
        )
        self.filmstrip_title.pack(side="left")
        tk.Label(
            fs_header,
            text="Aim for varied angles & lighting",
            bg=C_CARD,
            fg=C_MUTED,
            font=self._font(9),
        ).pack(side="right")

        self.thumbs_row = tk.Frame(self.filmstrip_card, bg=C_CARD, height=THUMB_H)
        self.thumbs_row.pack(fill="x")
        self.thumbs_row.pack_propagate(False)
        self.thumbs_placeholder = tk.Label(
            self.thumbs_row,
            text="Click 'Click Photo (SPACE)' or add existing pictures to populate previews here.",
            bg=C_INPUT,
            fg=C_MUTED,
            font=self._font(9),
        )
        self.thumbs_placeholder.pack(fill="both", expand=True)

        # Right column: Switchable sidebar panels
        self.right_col = tk.Frame(main, bg=C_BG, width=440)
        self.right_col.pack(side="right", fill="y")
        self.right_col.pack_propagate(False)

        self._build_live_sidebar()
        self._build_capture_sidebar()
        self.live_sidebar.pack(fill="both", expand=True)

        # 4. Bottom Status Strip
        self.status_var = tk.StringVar(value="Initializing FaceSense Studio…")
        footer = tk.Label(
            self.root,
            textvariable=self.status_var,
            bg="#0A0C10",
            fg=C_MUTED,
            font=self._font(9),
            anchor="w",
            padx=16,
            pady=6,
        )
        footer.pack(fill="x", side="bottom")

    def _build_live_sidebar(self):
        self.live_sidebar = tk.Frame(self.right_col, bg=C_BG)

        # Card 1: Registered People
        p_card = self._make_card(self.live_sidebar)
        p_card.pack(fill="x", pady=(0, 10))
        p_head = tk.Frame(p_card, bg=C_CARD)
        p_head.pack(fill="x", pady=(0, 8))
        tk.Label(
            p_head, text="Registered People", bg=C_CARD, fg=C_TEXT, font=self._font(11, "bold")
        ).pack(side="left")
        self.people_count_pill = tk.Label(
            p_head, text="0", bg=C_INPUT, fg=C_MUTED, font=self._font(9, "bold"), padx=8, pady=2
        )
        self.people_count_pill.pack(side="right")

        self.people_chips_frame = tk.Frame(p_card, bg=C_CARD)
        self.people_chips_frame.pack(fill="x", pady=(0, 8))

        self._make_button(
            p_card,
            "+  Register / Add Photos",
            lambda: self.switch_screen("capture"),
            bg=C_INPUT,
            fg=C_TEXT,
            hover_bg=C_HOVER,
            border=C_BORDER,
        ).pack(fill="x")

        # Card 2: Recognition Parameters
        r_card = self._make_card(self.live_sidebar)
        r_card.pack(fill="x", pady=(0, 10))
        tk.Label(
            r_card, text="Recognition Parameters", bg=C_CARD, fg=C_TEXT, font=self._font(11, "bold")
        ).pack(anchor="w", pady=(0, 8))

        s_head = tk.Frame(r_card, bg=C_CARD)
        s_head.pack(fill="x")
        tk.Label(
            s_head, text="Strictness Threshold", bg=C_CARD, fg=C_MUTED, font=self._font(9)
        ).pack(side="left")
        self.thresh_readout = tk.Label(
            s_head,
            text=f"{DEFAULT_COSINE_THRESHOLD:.2f}",
            bg=C_CARD,
            fg=C_EMERALD,
            font=self._font(10, "bold"),
        )
        self.thresh_readout.pack(side="right")

        tk.Scale(
            r_card,
            from_=0.40,
            to=0.75,
            resolution=0.01,
            orient="horizontal",
            showvalue=False,
            variable=self.threshold_var,
            command=lambda v: self.thresh_readout.config(text=f"{float(v):.2f}"),
            bg=C_CARD,
            fg=C_TEXT,
            activebackground=C_EMERALD,
            troughcolor=C_INPUT,
            highlightthickness=0,
            bd=0,
        ).pack(fill="x", pady=(4, 6))

        tk.Label(
            r_card,
            text=f"L2 ≤ {L2_MAX_DISTANCE:.2f}  ·  Margin ≥ {MIN_MARGIN:.2f}  ·  Min Face: {MIN_FACE_SIZE}px",
            bg=C_CARD,
            fg=C_MUTED,
            font=self._font(8),
        ).pack(anchor="w")

        # Card 3: Active Controls
        c_card = self._make_card(self.live_sidebar)
        c_card.pack(fill="x", pady=(0, 10))
        tk.Label(
            c_card, text="Active Controls", bg=C_CARD, fg=C_TEXT, font=self._font(11, "bold")
        ).pack(anchor="w", pady=(0, 8))

        self.btn_start_live = self._make_button(
            c_card,
            "●  Start Live Recognition",
            self.start_live_mode,
            bg=C_EMERALD,
            fg="#052E16",
            hover_bg="#34D399",
        )
        self.btn_start_live.pack(fill="x", pady=(0, 6))

        self._make_button(
            c_card,
            "📷  Add / Capture Photos",
            lambda: self.switch_screen("capture"),
            bg=C_AMBER,
            fg="#1C1917",
            hover_bg="#FBBF24",
        ).pack(fill="x", pady=(0, 6))

        self.btn_stop_live = self._make_button(
            c_card,
            "■  Stop Camera",
            self.stop_camera,
            bg=C_SLATE_BTN,
            fg=C_TEXT,
            hover_bg=C_HOVER,
            border=C_BORDER,
            state="disabled",
        )
        self.btn_stop_live.pack(fill="x")

        # Card 4: Real-time Log
        l_card = self._make_card(self.live_sidebar)
        l_card.pack(fill="both", expand=True)
        tk.Label(
            l_card, text="Real-time Log", bg=C_CARD, fg=C_TEXT, font=self._font(11, "bold")
        ).pack(anchor="w", pady=(0, 6))

        self.log_box = tk.Frame(l_card, bg=C_CARD)
        self.log_box.pack(fill="both", expand=True)
        self._refresh_log_box()

    def _build_capture_sidebar(self):
        self.capture_sidebar = tk.Frame(self.right_col, bg=C_BG)

        # Card 1: Trainee Profile
        t_card = self._make_card(self.capture_sidebar)
        t_card.pack(fill="x", pady=(0, 10))
        tk.Label(
            t_card, text="TRAINEE PROFILE", bg=C_CARD, fg=C_MUTED, font=self._font(8, "bold")
        ).pack(anchor="w", pady=(0, 4))
        tk.Label(
            t_card, text="Person Name", bg=C_CARD, fg=C_TEXT, font=self._font(10, "bold")
        ).pack(anchor="w", pady=(0, 6))

        self.name_entry = tk.Entry(
            t_card,
            textvariable=self.name_var,
            bg=C_INPUT,
            fg=C_TEXT,
            insertbackground=C_TEXT,
            font=self._font(11),
            relief="flat",
            highlightbackground=C_BORDER,
            highlightcolor=C_EMERALD,
            highlightthickness=1,
        )
        self.name_entry.pack(fill="x", ipady=7, pady=(0, 6))

        self.capture_meta_lbl = tk.Label(
            t_card,
            text="Enter a name, then start webcam or pick images.",
            bg=C_CARD,
            fg=C_MUTED,
            font=self._font(8),
            wraplength=280,
            justify="left",
        )
        self.capture_meta_lbl.pack(anchor="w")

        # Card 2: Capture Controls
        cc_card = self._make_card(self.capture_sidebar)
        cc_card.pack(fill="x", pady=(0, 10))
        tk.Label(
            cc_card, text="CAPTURE CONTROLS", bg=C_CARD, fg=C_MUTED, font=self._font(8, "bold")
        ).pack(anchor="w", pady=(0, 8))

        self.btn_open_cam_cap = self._make_button(
            cc_card,
            "Open Camera to Capture",
            self.start_capture_mode,
            bg="#2563EB",
            fg=C_TEXT,
            hover_bg="#3B82F6",
        )
        self.btn_open_cam_cap.pack(fill="x", pady=(0, 6))

        self.btn_click_photo = self._make_button(
            cc_card,
            "📷  Click Photo (SPACE)",
            self.click_photo,
            bg=C_AMBER,
            fg="#1C1917",
            hover_bg="#FBBF24",
            state="disabled",
        )
        self.btn_click_photo.pack(fill="x", pady=(0, 6))

        self._make_button(
            cc_card,
            "⬆  Add Existing Pictures",
            self.add_existing_pictures,
            bg=C_INPUT,
            fg=C_TEXT,
            hover_bg=C_HOVER,
            border=C_BORDER,
        ).pack(fill="x", pady=(0, 10))

        self.capture_count_lbl = tk.Label(
            cc_card,
            text="0 photos added this session",
            bg=C_INPUT,
            fg=C_TEXT,
            font=self._font(9, "bold"),
            padx=10,
            pady=6,
            anchor="w",
        )
        self.capture_count_lbl.pack(fill="x", pady=(0, 8))

        tip_box = tk.Frame(cc_card, bg="#131720", padx=10, pady=8, highlightbackground=C_BORDER, highlightthickness=1)
        tip_box.pack(fill="x")
        tk.Label(
            tip_box,
            text="Tip: Click 5–10+ photos turning slightly left/right and in different lighting for stronger matching.",
            bg="#131720",
            fg=C_MUTED,
            font=self._font(8),
            wraplength=260,
            justify="left",
        ).pack(anchor="w")

        # Card 3: Finish / Train
        done_card = self._make_card(self.capture_sidebar)
        done_card.pack(fill="x")

        self.btn_done_train = self._make_button(
            done_card,
            "✦  Done & Train Model",
            self.finish_capture_and_train,
            bg=C_EMERALD,
            fg="#052E16",
            hover_bg="#34D399",
        )
        self.btn_done_train.pack(fill="x", pady=(0, 6))

        self._make_button(
            done_card,
            "←  Back to Live Recognition",
            lambda: self.switch_screen("live"),
            bg=C_SLATE_BTN,
            fg=C_TEXT,
            hover_bg=C_HOVER,
            border=C_BORDER,
        ).pack(fill="x")

    # ── UI Refreshers ──────────────────────────────────────────────────────────
    def _refresh_people_chips(self):
        for w in self.people_chips_frame.winfo_children():
            w.destroy()

        people = sorted(self.person_profiles.items())
        self.people_count_pill.config(text=f"{len(people)} {'Person' if len(people) == 1 else 'People'}")

        if not people:
            tk.Label(
                self.people_chips_frame,
                text="No people registered yet.",
                bg=C_CARD,
                fg=C_MUTED,
                font=self._font(9),
            ).pack(anchor="w")
            return

        for name, info in people:
            chip = tk.Frame(
                self.people_chips_frame,
                bg=C_INPUT,
                highlightbackground=C_BORDER,
                highlightthickness=1,
                padx=8,
                pady=5,
            )
            chip.pack(fill="x", pady=2)
            tk.Label(
                chip, text=f"●  {name}", bg=C_INPUT, fg=C_EMERALD, font=self._font(9, "bold")
            ).pack(side="left")
            tk.Label(
                chip, text=f"{info['count']} photos", bg=C_INPUT, fg=C_MUTED, font=self._font(8)
            ).pack(side="right")

    def _refresh_log_box(self):
        for w in self.log_box.winfo_children():
            w.destroy()
        if not self.event_log:
            tk.Label(
                self.log_box,
                text="No detections logged yet.",
                bg=C_CARD,
                fg=C_MUTED,
                font=self._font(8),
            ).pack(anchor="w")
            return
        for entry in list(self.event_log):
            row = tk.Frame(self.log_box, bg=C_INPUT, padx=8, pady=5)
            row.pack(fill="x", pady=2)
            fg = C_CORAL if "Unknown" in entry else C_TEXT
            tk.Label(row, text=entry, bg=C_INPUT, fg=fg, font=self._font(8), anchor="w").pack(fill="x")

    def _refresh_filmstrip(self):
        for w in self.thumbs_row.winfo_children():
            w.destroy()
        self.thumb_photos.clear()

        self.filmstrip_title.config(text=f"Captured Photos ({self.capture_count})")
        if not self.thumb_paths:
            tk.Label(
                self.thumbs_row,
                text="Click 'Click Photo (SPACE)' or add existing pictures to populate previews here.",
                bg=C_INPUT,
                fg=C_MUTED,
                font=self._font(9),
            ).pack(fill="both", expand=True)
            return

        for idx, img_path in enumerate(list(self.thumb_paths), start=1):
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            photo = frame_to_photoimage(img, THUMB_W, THUMB_H)
            self.thumb_photos.append(photo)
            holder = tk.Frame(
                self.thumbs_row,
                bg=C_INPUT,
                highlightbackground=C_EMERALD if idx == len(self.thumb_paths) else C_BORDER,
                highlightthickness=1,
            )
            holder.pack(side="left", padx=(0, 8))
            tk.Label(holder, image=photo, bg=C_INPUT, bd=0).pack()

    def set_status(self, text: str, pill: str = None, pill_color: str = None):
        def _apply():
            self.status_var.set(text)
            if pill is not None:
                self.status_pill.config(text=pill, fg=pill_color or C_MUTED)
        self.root.after(0, _apply)

    def switch_screen(self, target: str):
        if target == self.screen:
            return
        self.stop_camera()
        self.screen = target
        if target == "live":
            self.capture_sidebar.pack_forget()
            self.filmstrip_card.pack_forget()
            self.live_sidebar.pack(fill="both", expand=True)
            self.tab_live_btn.config(bg=C_EMERALD, fg="#052E16")
            self.tab_capture_btn.config(bg=C_CARD, fg=C_TEXT)
            self.set_status("Live Recognition screen. Click 'Start Live Recognition' to begin.")
        else:
            self.live_sidebar.pack_forget()
            self.capture_sidebar.pack(fill="both", expand=True)
            self.filmstrip_card.pack(fill="x", pady=(10, 0))
            self.tab_capture_btn.config(bg=C_AMBER, fg="#1C1917")
            self.tab_live_btn.config(bg=C_CARD, fg=C_TEXT)
            self.set_status("Capture & Train screen. Enter a name and capture or add pictures.")
            self.name_entry.focus_set()

    # ── Model Loading & Training ───────────────────────────────────────────────
    def _init_models(self):
        try:
            detector, recognizer = load_models(status_cb=self.set_status)
            self.detector = detector
            self.recognizer = recognizer
            self._load_saved_embeddings()
            self.models_ready = True
            self.root.after(0, self._on_models_ready)
        except Exception as exc:
            self.root.after(0, lambda: messagebox.showerror("Model Load Error", str(exc)))
            self.set_status("Failed to load models.", "●  Model error", C_CORAL)

    def _on_models_ready(self):
        self._refresh_people_chips()
        self._add_log("YuNet + SFace models ready")
        if self.person_profiles:
            people = sorted(self.person_profiles.keys())
            self.video_label.config(
                image="",
                text=(
                    f"Models ready  ·  {len(people)} registered\n\n"
                    "Click 'Start Live Recognition' on the right to launch the camera."
                ),
            )
            self.set_status(f"Ready. Registered: {', '.join(people)}", "●  Ready", C_EMERALD)
        else:
            self.video_label.config(
                image="",
                text=(
                    "Welcome to FaceSense Studio\n\n"
                    "No people registered yet — click 'Capture & Train' to add your first person."
                ),
            )
            self.set_status("Ready. Register a person in Capture & Train to get started.", "●  Setup needed", C_AMBER)

    def _load_saved_embeddings(self):
        if EMBEDDINGS_PATH.exists():
            data = np.load(str(EMBEDDINGS_PATH), allow_pickle=True)
            self.known_embeddings = data["embeddings"]
            self.known_names = data["names"]
            self.person_profiles = build_person_profiles(self.known_embeddings, self.known_names)
        else:
            self.known_embeddings = None
            self.known_names = None
            self.person_profiles = {}

    def _ensure_ready(self) -> bool:
        if not self.models_ready:
            messagebox.showinfo("Please Wait", "Models are still loading. Try again in a moment.")
            return False
        return True

    def _get_person_dir(self):
        name = self.name_var.get().strip()
        if not name:
            messagebox.showwarning("Name Required", "Please enter the person's name first.")
            self.name_entry.focus_set()
            return None, None
        person_dir = DATASET_DIR / name
        person_dir.mkdir(parents=True, exist_ok=True)
        return name, person_dir

    def _open_camera(self) -> bool:
        self.stop_camera()
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            messagebox.showerror(
                "Camera Error", "Could not open the camera. Please check your webcam connection."
            )
            return False
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self.cap = cap
        return True

    # ── Capture & Import Flows ─────────────────────────────────────────────────
    def start_capture_mode(self):
        if not self._ensure_ready():
            return
        self.switch_screen("capture")
        name, person_dir = self._get_person_dir()
        if not name:
            return

        existing = [p for p in person_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS]
        if existing:
            add_more = messagebox.askyesnocancel(
                "Existing Photos Found",
                f"'{name}' already has {len(existing)} photo(s).\n\n"
                "Yes = Add more photos\n"
                "No = Replace existing photos\n"
                "Cancel = Go back",
            )
            if add_more is None:
                return
            if not add_more:
                shutil.rmtree(person_dir)
                person_dir.mkdir(parents=True, exist_ok=True)

        if not messagebox.askyesno(
            "Camera Permission",
            f"Allow FaceSense Studio to use your camera to capture photos of '{name}'?",
        ):
            return

        if not self._open_camera():
            return

        self.mode = "capture"
        self.capture_person_name = name
        self.capture_person_dir = person_dir
        self.capture_count = 0
        self.thumb_paths.clear()
        self._refresh_filmstrip()
        self.capture_count_lbl.config(text="0 photos added this session")
        self.capture_meta_lbl.config(text=f"Active profile: {name}")
        self.btn_click_photo.config(state="normal")
        self.set_status(
            f"Capture mode active for '{name}'. Press SPACE or click 'Click Photo' for each shot.",
            "●  Capture Mode",
            C_AMBER,
        )
        self._update_frame()

    def _on_space_key(self, event):
        if self.mode == "capture" and self.root.focus_get() != self.name_entry:
            self.click_photo()

    def click_photo(self):
        if self.mode != "capture" or self.last_clean_frame is None:
            return
        if self.last_target_face is None:
            self.set_status("No clear face detected — face the camera and try again.")
            return
        idx = get_next_photo_index(self.capture_person_dir)
        photo_path = self.capture_person_dir / f"cam_{idx:03d}.jpg"
        cv2.imwrite(str(photo_path), self.last_clean_frame)
        self.capture_count += 1
        self.thumb_paths.append(photo_path)
        self.flash_until = time.time() + 0.14
        self.capture_count_lbl.config(text=f"{self.capture_count} photo(s) added this session")
        self._refresh_filmstrip()
        self.set_status(
            f"Saved photo #{self.capture_count} for '{self.capture_person_name}'. "
            "Vary angle/lighting or click 'Done & Train Model'."
        )

    def add_existing_pictures(self):
        if not self._ensure_ready():
            return
        self.switch_screen("capture")
        name, person_dir = self._get_person_dir()
        if not name:
            return

        existing = [p for p in person_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS]
        if existing:
            add_more = messagebox.askyesnocancel(
                "Existing Photos Found",
                f"'{name}' already has {len(existing)} photo(s).\n\n"
                "Yes = Add more pictures\n"
                "No = Replace existing pictures\n"
                "Cancel = Go back",
            )
            if add_more is None:
                return
            if not add_more:
                shutil.rmtree(person_dir)
                person_dir.mkdir(parents=True, exist_ok=True)

        paths = filedialog.askopenfilenames(
            title=f"Select photos for {name}",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp *.webp")],
        )
        if not paths:
            return

        added = 0
        skipped = 0
        for p in paths:
            src = Path(p)
            img = cv2.imread(str(src))
            if img is None:
                skipped += 1
                continue
            faces = detect_faces(img, self.detector)
            if len(faces) == 0:
                skipped += 1
                continue
            idx = get_next_photo_index(person_dir)
            dest = person_dir / f"img_{idx:03d}{src.suffix.lower()}"
            shutil.copy2(src, dest)
            self.thumb_paths.append(dest)
            added += 1

        if added > 0:
            self.capture_count += added
            self.capture_count_lbl.config(text=f"{self.capture_count} photo(s) added this session")
            self._refresh_filmstrip()
            self.set_status(f"Added {added} picture(s) for '{name}' (skipped {skipped}). Training…")
            self.train_embeddings()
        else:
            messagebox.showwarning(
                "No Faces Found",
                "Could not detect a clear face in the selected image(s).",
            )

    def finish_capture_and_train(self):
        self.stop_camera()
        if self.train_embeddings():
            self.switch_screen("live")

    def train_embeddings(self) -> bool:
        if not DATASET_DIR.exists():
            return False
        self.set_status("Training SFace model from your pictures…", "●  Training…", C_AMBER)
        self.root.update_idletasks()

        embeddings = []
        names = []
        for person_dir in sorted(DATASET_DIR.iterdir()):
            if not person_dir.is_dir():
                continue
            for img_path in sorted(person_dir.iterdir()):
                if img_path.suffix.lower() not in IMAGE_EXTENSIONS:
                    continue
                img = cv2.imread(str(img_path))
                if img is None:
                    continue
                faces = detect_faces(img, self.detector)
                if len(faces) == 0:
                    continue
                best_face = max(faces, key=lambda r: r[2] * r[3])
                embeddings.append(extract_embedding(img, best_face, self.recognizer))
                names.append(person_dir.name)

        if not embeddings:
            self.set_status("No usable face photos found yet.", "●  Ready", C_AMBER)
            return False

        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        emb_arr = np.array(embeddings, dtype=np.float32)
        name_arr = np.array(names, dtype=object)
        np.savez(str(EMBEDDINGS_PATH), embeddings=emb_arr, names=name_arr)
        self.known_embeddings = emb_arr
        self.known_names = name_arr
        self.person_profiles = build_person_profiles(emb_arr, name_arr)
        self._refresh_people_chips()

        summary = ", ".join(f"{k} ({v['count']})" for k, v in sorted(self.person_profiles.items()))
        self._add_log(f"Model updated ({len(embeddings)} photos)")
        self.set_status(f"Model trained: {summary}", "●  Ready", C_EMERALD)
        self.video_label.config(
            image="",
            text=f"Model Ready\n{summary}\n\nClick 'Start Live Recognition' to test.",
        )
        return True

    # ── Live Recognition ───────────────────────────────────────────────────────
    def identify_face(self, feature: np.ndarray):
        if not self.person_profiles:
            return "Unknown Person", (68, 68, 239), "Unknown"

        threshold = float(self.threshold_var.get())
        results = []
        for person_name, profile in self.person_profiles.items():
            centroid = profile["centroid"]
            embs = profile["embs"]
            centroid_cos = float(np.dot(feature, centroid))
            max_cos = float(np.max(embs @ feature))
            combined_cos = 0.65 * centroid_cos + 0.35 * max_cos
            l2_dist = float(np.linalg.norm(feature - centroid))
            results.append((combined_cos, l2_dist, person_name))

        results.sort(key=lambda item: item[0], reverse=True)
        best_comb, best_l2, best_name = results[0]
        second_comb = results[1][0] if len(results) > 1 else -1.0

        if best_comb < threshold or best_l2 > L2_MAX_DISTANCE:
            return "Unknown Person", (68, 68, 239), "Unknown"
        if len(results) > 1 and (best_comb - second_comb) < MIN_MARGIN:
            return "Unknown Person", (68, 68, 239), "Unknown"

        pct = max(0, min(100, int(round(best_comb * 100))))
        return f"{best_name} · {pct}%", (129, 185, 16), best_name  # Emerald BGR

    def start_live_mode(self):
        if not self._ensure_ready():
            return
        if not self.person_profiles:
            messagebox.showinfo(
                "No Registered Faces",
                "Register at least one person first in Capture & Train.",
            )
            self.switch_screen("capture")
            return
        self.switch_screen("live")
        if not self._open_camera():
            return

        self.mode = "live"
        self.btn_stop_live.config(state="normal")
        self.btn_start_live.config(text="●  Live Recognition Active")
        self._add_log("Live stream started")
        self.set_status("Live recognition running.", "●  Live Stream", C_EMERALD)
        self._update_frame()

    def _update_frame(self):
        if self.cap is None or self.mode == "idle":
            return

        ret, frame = self.cap.read()
        if ret:
            frame = cv2.flip(frame, 1)
            clean_frame = frame.copy()
            faces = detect_faces(clean_frame, self.detector)

            if self.mode == "capture":
                self.last_clean_frame = clean_frame
                self.last_target_face = (
                    max(faces, key=lambda r: r[2] * r[3]) if len(faces) > 0 else None
                )
                if self.last_target_face is not None:
                    draw_corner_box(frame, self.last_target_face, "Face Ready", (129, 185, 16))
                if time.time() < self.flash_until:
                    overlay = frame.copy()
                    cv2.rectangle(
                        overlay, (0, 0), (frame.shape[1], frame.shape[0]), (255, 255, 255), -1
                    )
                    cv2.addWeighted(overlay, 0.35, frame, 0.65, 0, frame)

            elif self.mode == "live":
                for face_row in faces:
                    feat = extract_embedding(clean_frame, face_row, self.recognizer)
                    label, color_bgr, key_name = self.identify_face(feat)
                    draw_corner_box(frame, face_row, label, color_bgr)
                    if key_name == "Unknown":
                        self._add_log("Unknown Person detected", key="unknown", cooldown=3.0)
                    else:
                        self._add_log(f"{label} recognized", key=key_name, cooldown=3.0)

                # Bottom translucent-style telemetry chip on video
                chip_txt = f"Detected: {len(faces)} face{'s' if len(faces) != 1 else ''}  ·  Strictness: {self.threshold_var.get():.2f}"
                cv2.rectangle(frame, (12, frame.shape[0] - 38), (340, frame.shape[0] - 10), (22, 26, 34), -1)
                cv2.putText(
                    frame,
                    chip_txt,
                    (22, frame.shape[0] - 19),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.52,
                    (226, 232, 240),
                    1,
                    cv2.LINE_AA,
                )

            try:
                photo = frame_to_photoimage(frame, PREVIEW_W, PREVIEW_H)
                self.current_photo = photo
                self.video_label.config(image=photo, text="")
            except Exception as exc:
                self.set_status(f"Display error: {exc}")

        self.after_id = self.root.after(15, self._update_frame)

    def stop_camera(self):
        was_active = self.mode != "idle"
        self.mode = "idle"
        if self.after_id is not None:
            self.root.after_cancel(self.after_id)
            self.after_id = None
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.last_clean_frame = None
        self.last_target_face = None
        if hasattr(self, "btn_click_photo"):
            self.btn_click_photo.config(state="disabled")
        if hasattr(self, "btn_stop_live"):
            self.btn_stop_live.config(state="disabled")
        if hasattr(self, "btn_start_live"):
            self.btn_start_live.config(text="●  Start Live Recognition")
        if was_active and self.models_ready:
            self.video_label.config(
                image="",
                text="Camera stopped.\n\nUse the controls on the right to continue.",
            )
            self.set_status("Camera stopped.", "●  Idle", C_MUTED)

    def on_close(self):
        self.stop_camera()
        self.root.destroy()


def enable_windows_dpi_awareness():
    """Render the Tkinter window at crisp native 1080p+ DPI on Windows."""
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)  # Per-monitor DPI aware
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


def main():
    enable_windows_dpi_awareness()
    root = tk.Tk()
    app = FaceSenseStudioApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()