
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import cv2

from sklearn.cluster import KMeans
from scipy.interpolate import griddata

import chess
import chess.engine
import chess.svg

# -----------------------------------------------------------------------------
# Grid construction & drawing
# -----------------------------------------------------------------------------

def complete_grid(crossings: Sequence[Sequence[int]], image_shape: Tuple[int, int, int], *, grid_size: int = 7) -> np.ndarray:

    crossings = np.asarray(crossings, dtype=float)
    g = int(grid_size)
    if crossings.ndim != 2 or crossings.shape[1] != 2:
        raise ValueError("crossings must be of shape (N, 2)")

    # Fast path: exact count
    if len(crossings) == g * g:
        crossings_sorted = sorted(crossings.tolist(), key=lambda p: (p[1], p[0]))
        grid = np.array(crossings_sorted, dtype=float).reshape(g, g, 2)
        return grid

    # Warn via print (kept quiet in Streamlit UI)
    print(f"[chess_utils.complete_grid] Detected {len(crossings)} points; estimating to {g}x{g}…")

    # Cluster rows by Y into g groups
    kmeans = KMeans(n_clusters=g, random_state=0, n_init=10)
    row_labels = kmeans.fit_predict(crossings[:, 1].reshape(-1, 1))

    # Sort rows by their centroid (top to bottom)
    centroids = [(i, crossings[row_labels == i][:, 1].mean()) for i in range(g) if np.any(row_labels == i)]
    centroids.sort(key=lambda t: t[1])
    label_order = [i for (i, _y) in centroids]

    sorted_rows: List[np.ndarray] = []
    for lab in label_order:
        row_pts = crossings[row_labels == lab]
        row_pts = row_pts[row_pts[:, 0].argsort()]  # sort by X within the row
        if len(row_pts) != g and len(row_pts) >= 2:
            # interpolate to g points across X span
            xs = row_pts[:, 0]
            ys = row_pts[:, 1]
            xs_new = np.linspace(xs.min(), xs.max(), g)
            ys_new = np.interp(xs_new, xs, ys)
            row_pts = np.column_stack([xs_new, ys_new])
        elif len(row_pts) == 1:
            # single point: replicate across X (fallback)
            x = row_pts[0, 0]
            xs_new = np.linspace(x - g//2, x + g//2, g)
            row_pts = np.column_stack([xs_new, np.full(g, row_pts[0, 1])])
        sorted_rows.append(row_pts[:g] if len(row_pts) >= g else row_pts)

    # Build grid with NaNs then fill
    grid = np.full((g, g, 2), np.nan, dtype=float)
    for i, row in enumerate(sorted_rows[:g]):
        r = np.asarray(row, dtype=float)
        if r.shape[0] < g and r.shape[0] > 1:
            xs = r[:, 0]
            ys = r[:, 1]
            xs_new = np.linspace(xs.min(), xs.max(), g)
            ys_new = np.interp(xs_new, xs, ys)
            r = np.column_stack([xs_new, ys_new])
        elif r.shape[0] == 1:
            x = r[0, 0]
            xs_new = np.linspace(x - g//2, x + g//2, g)
            r = np.column_stack([xs_new, np.full(g, r[0, 1])])
        grid[i, : min(g, r.shape[0])] = r[:g]

    # Interpolate any remaining NaNs using griddata over index space
    known = []
    for i in range(g):
        for j in range(g):
            if not np.isnan(grid[i, j]).any():
                known.append([i, j, grid[i, j, 0], grid[i, j, 1]])
    known = np.array(known)

    missing = [(i, j) for i in range(g) for j in range(g) if np.isnan(grid[i, j]).any()]
    if len(missing) > 0 and known.size > 0:
        known_idx = known[:, :2]
        known_xy = known[:, 2:]
        est_xy = griddata(known_idx, known_xy, np.array(missing), method="cubic")
        for (ij, xy) in zip(missing, est_xy):
            grid[ij[0], ij[1]] = xy

    return grid


def compute_line_equation(p1: Sequence[int], p2: Sequence[int], img_shape: Tuple[int, int, int]) -> Tuple[Tuple[int, int], Tuple[int, int]]:
    """
    Compute an infinite line through points p1 & p2 and clip it to image bounds.
    Returns endpoints within the image.
    """
    x1, y1 = int(p1[0]), int(p1[1])
    x2, y2 = int(p2[0]), int(p2[1])

    H, W = img_shape[0], img_shape[1]

    # Vertical line
    if x1 == x2:
        return (x1, 0), (x1, H - 1)

    slope = (y2 - y1) / (x2 - x1)
    intercept = y1 - slope * x1

    # Intersections with borders
    x_min, x_max = 0, W - 1
    y_min, y_max = 0, H - 1

    # Avoid division by zero for horizontal
    s = slope if abs(slope) > 1e-12 else 1e-12

    y_xmin = int(round(slope * x_min + intercept))
    y_xmax = int(round(slope * x_max + intercept))
    x_ymin = int(round((y_min - intercept) / s))
    x_ymax = int(round((y_max - intercept) / s))

    candidates = [
        (x_min, y_xmin),
        (x_max, y_xmax),
        (x_ymin, y_min),
        (x_ymax, y_max),
    ]

    valid = [(int(x), int(y)) for (x, y) in candidates if 0 <= x < W and 0 <= y < H]
    if len(valid) < 2:
        return (x1, y1), (x2, y2)
    # Choose farthest two points to span
    if len(valid) > 2:
        # pick extremes by x then y
        valid = sorted(valid)
        return valid[0], valid[-1]
    return valid[0], valid[1]


def draw_infinite_grid(image: np.ndarray, grid: np.ndarray) -> Tuple[np.ndarray, List[np.ndarray], List[np.ndarray]]:
    """
    Draw extended grid lines given a structured grid of intersections.

    Parameters
    ----------
    image : np.ndarray (H, W, 3) RGB/BGR
    grid : np.ndarray (R, C, 2)

    Returns
    -------
    image_out : np.ndarray
        Image with grid lines drawn (in place on a copy recommended by caller).
    horizontal_lines : list of np.ndarray of shape (2, 2)
    vertical_lines   : list of np.ndarray of shape (2, 2)
    """
    H, W = image.shape[:2]
    horizontal_lines: List[np.ndarray] = []
    vertical_lines: List[np.ndarray] = []

    # Horizontal lines (each row)
    for row in grid:
        p1, p2 = row[0], row[-1]
        a, b = compute_line_equation(p1, p2, image.shape)
        horizontal_lines.append(np.array([a, b], dtype=int))
        cv2.line(image, a, b, (0, 255, 0), 2)

    # Vertical lines (each column)
    for c in range(grid.shape[1]):
        p1, p2 = grid[0, c], grid[-1, c]
        a, b = compute_line_equation(p1, p2, image.shape)
        vertical_lines.append(np.array([a, b], dtype=int))
        cv2.line(image, a, b, (0, 255, 0), 2)

    return image, horizontal_lines, vertical_lines


# -----------------------------------------------------------------------------
# Line intersection helpers
# -----------------------------------------------------------------------------

def intersect_horizontal_line_with_line(grid_line: Sequence[Sequence[int]], y_val: float) -> Optional[float]:
    """Return x where the (infinite) grid_line crosses y = y_val. None if parallel."""
    (x1, y1), (x2, y2) = grid_line
    if abs(x2 - x1) < 1e-12:
        return float(x1)  # vertical line
    slope = (y2 - y1) / (x2 - x1)
    intercept = y1 - slope * x1
    if abs(slope) < 1e-12:
        return None  # nearly horizontal → ambiguous/none
    return (y_val - intercept) / slope


def intersect_vertical_line_with_line(grid_line: Sequence[Sequence[int]], x_val: float) -> Optional[float]:
    """Return y where the (infinite) grid_line crosses x = x_val. None if parallel."""
    (x1, y1), (x2, y2) = grid_line
    if abs(y2 - y1) < 1e-12:
        return float(y1)  # horizontal line
    if abs(x2 - x1) < 1e-12:
        return None  # nearly vertical → ambiguous/none
    slope = (y2 - y1) / (x2 - x1)
    intercept = y1 - slope * x1
    return slope * x_val + intercept


def count_vertical_boundaries(piece_center: Sequence[int], vertical_lines: Sequence[np.ndarray]) -> int:
    """
    How many vertical grid lines lie strictly to the left of the piece center?
    Used to derive the column index (0..7) after clamping.
    """
    x_piece, y_piece = int(piece_center[0]), int(piece_center[1])
    count = 0
    for line in vertical_lines:
        x_int = intersect_horizontal_line_with_line(line, y_piece)
        if x_int is not None and x_piece > x_int:
            count += 1
    return int(count)


def count_horizontal_boundaries(piece_center: Sequence[int], horizontal_lines: Sequence[np.ndarray]) -> int:
    """
    How many horizontal grid lines lie strictly above the piece center?
    Used to derive the row index (0..7) after clamping.
    """
    x_piece, y_piece = int(piece_center[0]), int(piece_center[1])
    count = 0
    for line in horizontal_lines:
        y_int = intersect_vertical_line_with_line(line, x_piece)
        if y_int is not None and y_piece > y_int:
            count += 1
    return int(count)


# -----------------------------------------------------------------------------
# Conflict resolution
# -----------------------------------------------------------------------------

def flexible_priority_assignments(square_assignments: Dict[str, List[Tuple[str, Tuple[int, int]]]]) -> Dict[str, Tuple[str, Tuple[int, int]]]:
    """
    Resolve conflicts when multiple pieces are assigned to the same square.

    Priority strategy:
      - Prefer non-kings if there are non-king candidates
      - Prefer piece types not yet placed elsewhere (to encourage variety)
      - Otherwise use explicit priority order: bishop > queen > rook > knight

    Parameters
    ----------
    square_assignments : dict
        { "e4": [(piece_name, (cx, cy)), ...], ... }

    Returns
    -------
    dict
        { "e4": (chosen_piece_name, (cx, cy)), ... }
    """
    flexible_priority = {
        "white-bishop": 1, "black-bishop": 1,
        "white-queen": 2,  "black-queen": 2,
        "white-rook": 3,   "black-rook": 3,
        "white-knight": 4, "black-knight": 4,
    }

    placed_counts = {k: 0 for k in flexible_priority}
    resolved: Dict[str, Tuple[str, Tuple[int, int]]] = {}

    for square, candidates in square_assignments.items():
        if not candidates:
            continue
        if len(candidates) == 1:
            chosen = candidates[0]
        else:
            non_kings = [p for p in candidates if p[0] not in ("white-king", "black-king")]
            pool = non_kings if non_kings else candidates
            # Prefer pieces not yet placed
            unseen = [p for p in pool if p[0] in flexible_priority and placed_counts[p[0]] == 0]
            if unseen:
                chosen = min(unseen, key=lambda p: flexible_priority.get(p[0], 999))
            else:
                chosen = min(pool, key=lambda p: flexible_priority.get(p[0], 999))
        resolved[square] = chosen
        if chosen[0] in placed_counts:
            placed_counts[chosen[0]] += 1
    return resolved


# -----------------------------------------------------------------------------
# Board orientation & FEN conversion
# -----------------------------------------------------------------------------

def reorient_board(board: np.ndarray) -> np.ndarray:
    """
    Choose the rotation (0/90/180/270) that best places white pieces toward the bottom
    and black pieces toward the top.

    Input: 8x8 array of strings ("white-pawn", "black-king", or "")
    Output: 8x8 array in chosen orientation
    """
    rotations = {
        0: board,
        90: np.rot90(board, k=3),
        180: np.rot90(board, k=2),
        270: np.rot90(board, k=1),
    }
    best_score = -1e9
    best_key = 0

    for deg, arr in rotations.items():
        white_rows: List[int] = []
        black_rows: List[int] = []
        for r in range(8):
            for c in range(8):
                piece = arr[r, c]
                if isinstance(piece, str) and piece.startswith("white"):
                    white_rows.append(r)
                elif isinstance(piece, str) and piece.startswith("black"):
                    black_rows.append(r)
        if white_rows and black_rows:
            score = min(white_rows) - max(black_rows)
        else:
            score = -1e9
        if score > best_score:
            best_score = score
            best_key = deg

    return rotations[best_key]


def df_to_fen(df: pd.DataFrame) -> str:
    """
    Convert a board DataFrame to a FEN piece placement string (no side to move or castling fields).

    The DataFrame is expected to have 8 rows (index often 8..1) and 8 columns ('a'..'h').
    Cell values are strings like "white-king" or "" (empty).
    """
    mapping = {
        "white-king": "K",
        "white-queen": "Q",
        "white-rook": "R",
        "white-bishop": "B",
        "white-knight": "N",
        "white-pawn": "P",
        "black-king": "k",
        "black-queen": "q",
        "black-rook": "r",
        "black-bishop": "b",
        "black-knight": "n",
        "black-pawn": "p",
    }

    fen_rows: List[str] = []
    for rank in df.index:  # assume already ordered top→bottom
        row_str = ""
        empty = 0
        for file in df.columns:
            piece = df.loc[rank, file]
            if not piece or (isinstance(piece, float) and np.isnan(piece)):
                empty += 1
            else:
                if empty:
                    row_str += str(empty)
                    empty = 0
                s = str(piece).strip().lower()
                row_str += mapping.get(s, s)
        if empty:
            row_str += str(empty)
        fen_rows.append(row_str)
    return "/".join(fen_rows)


# -----------------------------------------------------------------------------
# Label normalization & Stockfish integration
# -----------------------------------------------------------------------------

def normalize_label_for_df(piece_label: str) -> str:
    """
    Normalize model/YOLO class names to canonical df_to_fen labels:
    'white-king', 'black-queen', etc.
    """
    s = piece_label.strip().lower().replace("_", "-")
    synonyms = {
        "whiteking": "white-king",
        "blackking": "black-king",
        "whitequeen": "white-queen",
        "blackqueen": "black-queen",
        "whiterook": "white-rook",
        "blackrook": "black-rook",
        "whitebishop": "white-bishop",
        "blackbishop": "black-bishop",
        "whiteknight": "white-knight",
        "blackknight": "black-knight",
        "whitepawn": "white-pawn",
        "blackpawn": "black-pawn",
    }
    return synonyms.get(s.replace("-", ""), s)


def get_best_move(fen: str, stockfish_path: str = "stockfish", movetime_ms: int = 1000) -> str:
    """
    Compute best move (UCI) for the given FEN using Stockfish.
    Returns empty string if engine is unavailable.
    """
    board = chess.Board(fen)
    try:
        with chess.engine.SimpleEngine.popen_uci(stockfish_path) as engine:
            info = engine.analyse(board, chess.engine.Limit(time=max(0.05, movetime_ms / 1000.0)))
            if "pv" in info and info["pv"]:
                return info["pv"][0].uci()
            result = engine.play(board, chess.engine.Limit(time=max(0.05, movetime_ms / 1000.0)))
            return result.move.uci() if result and result.move else ""
    except FileNotFoundError:
        # Engine is not installed or not on PATH
        return ""
    except Exception:
        return ""


def svg_board_with_move(fen: str, uci_move: str = "", size: int = 500) -> str:
    """
    Return SVG markup for the position in FEN, optionally with an arrow for uci_move.
    """
    board = chess.Board(fen)
    arrows: List[chess.svg.Arrow] = []
    if uci_move:
        try:
            mv = chess.Move.from_uci(uci_move)
            arrows = [chess.svg.Arrow(mv.from_square, mv.to_square)]
        except Exception:
            arrows = []
    return chess.svg.board(board, size=size, arrows=arrows)


__all__ = [
    # grid
    "complete_grid",
    "compute_line_equation",
    "draw_infinite_grid",
    # intersections & counting
    "intersect_horizontal_line_with_line",
    "intersect_vertical_line_with_line",
    "count_vertical_boundaries",
    "count_horizontal_boundaries",
    # conflicts, orientation, fen
    "flexible_priority_assignments",
    "reorient_board",
    "df_to_fen",
    # labels, engine, svg
    "normalize_label_for_df",
    "get_best_move",
    "svg_board_with_move",
]


if __name__ == "__main__":
    # Optional: lightweight self-check (no heavy I/O)
    print("chess_utils imported and ready.")