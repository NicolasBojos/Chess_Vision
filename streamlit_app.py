# streamlit_app.py
from pathlib import Path
import sys, asyncio
import numpy as np
import pandas as pd
import cv2
from PIL import Image
import streamlit as st
from ultralytics import YOLO

# Local utils
try:
    SCRIPT_DIR = Path(__file__).parent.resolve()
except NameError:
    SCRIPT_DIR = Path.cwd().resolve()
sys.path.append(str(SCRIPT_DIR))
import chess_utils  # our helpers

# Optional: Windows event loop policy
try:
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
except Exception:
    pass

st.set_page_config(page_title="Chess Vision + Stockfish", layout="wide")
st.title("♟ Chessboard & Piece Detection → FEN → Stockfish Best Moves")

# Sidebar controls
with st.sidebar:
    st.header("Detection Settings")
    board_iou  = st.slider("Board NMS IoU", 0.1, 0.9, 0.6, 0.05)
    board_conf = st.slider("Board Confidence", 0.05, 0.9, 0.35, 0.05)
    piece_iou  = st.slider("Piece NMS IoU",  0.1, 0.9, 0.5, 0.05)
    piece_conf = st.slider("Piece Confidence",0.05, 0.9, 0.32, 0.01)
    max_side   = st.select_slider("Max image side (px)", options=[800,1000,1200,1400,1600,2000], value=1600)
    sf_path    = st.text_input("Stockfish path/command", value="stockfish")
    sf_time_ms = st.slider("Stockfish movetime (ms)", 200, 3000, 1000, 100)

@st.cache_resource(show_spinner="Loading YOLO models…")
def load_models():
    bp = SCRIPT_DIR / "runs" / "detect_board" / "train" / "weights" / "best.pt"
    pp = SCRIPT_DIR / "runs" / "detect_pieces" / "train" / "weights" / "best.pt"
    if not bp.exists():
        raise FileNotFoundError(f"Board model not found: {bp}")
    if not pp.exists():
        raise FileNotFoundError(f"Piece model not found: {pp}")
    return YOLO(str(bp)), YOLO(str(pp))

def crossings_from_bbox(bbox, rows=9, cols=9):
    x1, y1, x2, y2 = bbox
    xs = np.linspace(x1, x2, cols)
    ys = np.linspace(y1, y2, rows)
    grid = np.zeros((rows, cols, 2), dtype=np.int32)
    for i, yy in enumerate(ys):
        for j, xx in enumerate(xs):
            grid[i, j] = (int(round(xx)), int(round(yy)))
    return grid

def clamp_square_index(k, n=8):
    return max(0, min(n-1, k-1))

# Load models once
try:
    board_model, piece_model = load_models()
    st.success("✅ Models loaded")
except Exception as e:
    st.error(f"⚠ Model load failed: {e}")
    st.stop()

uploaded = st.file_uploader("📂 Upload a Chessboard Image", type=["jpg", "jpeg", "png"])
if not uploaded:
    st.info("Upload an image to begin.")
    st.stop()

# Read and optionally downscale
img_rgb = np.array(Image.open(uploaded).convert("RGB"))
h, w = img_rgb.shape[:2]
scale = min(1.0, max_side / max(h, w))
if scale < 1.0:
    img_rgb = cv2.resize(img_rgb, (int(w*scale), int(h*scale)), interpolation=cv2.INTER_AREA)

st.image(img_rgb, caption="📷 Uploaded Image", use_column_width=True)

# 1) Board detection
st.subheader("1) Board Detection")
try:
    board_pred = board_model(img_rgb, iou=board_iou, conf=board_conf, agnostic_nms=True, verbose=False)[0]
except Exception as e:
    st.error(f"⚠ Board detection failed: {e}")
    st.stop()

if not board_pred.boxes or len(board_pred.boxes) == 0:
    st.error("⚠ No board detected.")
    st.stop()

b = board_pred.boxes.data.cpu().numpy()
b = b[b[:,4].argsort()[::-1]]
x1, y1, x2, y2, conf, cls = b[0]
img_vis = img_rgb.copy()
cv2.rectangle(img_vis, (int(x1),int(y1)), (int(x2),int(y2)), (0,255,0), 2)
st.image(img_vis, caption="🟩 Board bbox", use_column_width=True)

# 2) Build grid & draw infinite lines
grid = crossings_from_bbox((x1, y1, x2, y2), rows=9, cols=9)
img_grid, H, V = chess_utils.draw_infinite_grid(img_rgb.copy(), grid)
st.image(img_grid, caption="🟩 Grid overlaid", use_column_width=True)

# 3) Piece detection
st.subheader("2) Piece Detection")
try:
    piece_pred = piece_model(img_rgb, iou=piece_iou, conf=piece_conf, agnostic_nms=True, verbose=False)[0]
except Exception as e:
    st.error(f"⚠ Piece detection failed: {e}")
    st.stop()

if not piece_pred.boxes or len(piece_pred.boxes) == 0:
    st.warning("ℹ No pieces detected.")
    st.stop()

names = getattr(piece_model, "names", getattr(piece_model.model, "names", {}))
detected = []
overlay = img_rgb.copy()
for (px1,py1,px2,py2,pconf,pcl) in piece_pred.boxes.data.cpu().numpy():
    cx, cy = int((px1+px2)/2), int((py1+py2)/2)
    raw = names.get(int(pcl), str(int(pcl)))
    label = chess_utils.normalize_label_for_df(raw)
    detected.append(((cx, cy), label))
    cv2.circle(overlay, (cx,cy), 6, (255,0,0), -1)
st.image(overlay, caption="🔵 Piece centers", use_column_width=True)

# 4) Map to squares
st.subheader("3) Map Pieces to Squares")
square_assignments = {}
for (center, label) in detected:
    col_cross = chess_utils.count_vertical_boundaries(center, V)
    row_cross = chess_utils.count_horizontal_boundaries(center, H)
    c = clamp_square_index(col_cross, n=8)
    r = clamp_square_index(row_cross, n=8)
    square_assignments.setdefault((r,c), []).append((label, center))

# Resolve conflicts using your util (expects algebraic)
files = ['a','b','c','d','e','f','g','h']
tmp = {}
for (r,c), plist in square_assignments.items():
    sq = f"{files[c]}{8-r}"
    tmp.setdefault(sq, []).extend(plist)
resolved = chess_utils.flexible_priority_assignments(tmp) if tmp else {}

# Build 8x8, reorient, FEN
st.subheader("4) Reconstruct FEN")
arr = np.full((8,8), "", dtype=object)
file_to_c = {f:i for i,f in enumerate(files)}
for sq_name, (piece_name, _center) in resolved.items():
    f = sq_name[0]; rank = int(sq_name[1])
    r = 8 - rank; c = file_to_c[f]
    arr[r,c] = piece_name

arr = chess_utils.reorient_board(arr)
df = pd.DataFrame(arr, index=list(range(8,0,-1)), columns=files)
fen = chess_utils.df_to_fen(df)
st.code(fen, language="text")

# 5) Stockfish: best moves for both sides
st.subheader("5) Stockfish Best Moves")
col_w, col_b = st.columns(2)

with col_w:
    st.markdown("**White to move**")
    fen_w = fen + " w KQkq - 0 1"
    best_w = chess_utils.get_best_move(fen_w, stockfish_path=sf_path, movetime_ms=sf_time_ms)
    st.write(f"Best move (UCI): `{best_w or 'N/A'}`")
    svg_w = chess_utils.svg_board_with_move(fen_w, best_w, size=500)
    st.components.v1.html(svg_w, height=520)

with col_b:
    st.markdown("**Black to move**")
    fen_b = fen + " b KQkq - 0 1"
    best_b = chess_utils.get_best_move(fen_b, stockfish_path=sf_path, movetime_ms=sf_time_ms)
    st.write(f"Best move (UCI): `{best_b or 'N/A'}`")
    svg_b = chess_utils.svg_board_with_move(fen_b, best_b, size=500)
    st.components.v1.html(svg_b, height=520)

st.success("✅ Done")
