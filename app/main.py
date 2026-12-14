"""Perception Lab: a minimal image editor with built-in aerial object detectors.

Workflow: (1) choose and load a detection model, (2) open an image,
(3) run detection, then edit the image, re-run and watch what the AI reports.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import sys
import time
import traceback

import numpy as np
from PIL import Image
from PySide6.QtCore import QObject, QPointF, QRectF, QSize, Qt, QThread, QTimer, QUrl, Signal
from PySide6.QtGui import (QAction, QColor, QDesktopServices, QFont, QIcon, QImage, QKeySequence, QPainter, QPen, QPixmap,
                           QPolygonF)
from PySide6.QtWidgets import (QApplication, QButtonGroup, QCheckBox, QComboBox, QDockWidget, QFileDialog,
                               QFrame, QGridLayout, QHBoxLayout, QLabel, QListWidget, QListWidgetItem,
                               QMainWindow, QMessageBox, QPushButton, QScrollArea, QSlider, QSplitter,
                               QTabWidget, QToolButton, QVBoxLayout, QWidget)

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

import imageops  # noqa: E402
from detector import Detector  # noqa: E402

DATASET_DIR = os.path.join(ROOT, "dataset")
PATCH_DIR = os.path.join(ROOT, "adversarial", "patches")
CASE_DIR = os.path.join(ROOT, "cases")
RUN_DIR = os.path.join(ROOT, "runs")
RUN_LOG = os.path.join(RUN_DIR, "run_log.csv")
RUN_FIELDS = ["time", "kind", "run_id", "image", "image_sha", "edited", "model", "threshold",
              "aircraft", "other_objects", "mean_score", "crosscheck"]
MODEL_DIR = os.path.join(ROOT, "models")
SAVE_DIR = os.path.join(ROOT, "my_edits")
IMAGE_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")

# (label shown in the dropdown, file, short name)
MODELS = [
    ("YOLO11n-OBB · nano · fastest, least accurate", "yolo11n-obb.onnx", "YOLO11n"),
    ("YOLO11s-OBB · small · balanced", "yolo11s-obb.onnx", "YOLO11s"),
    ("YOLO11m-OBB · medium · most accurate, slowest", "yolo11m-obb.onnx", "YOLO11m"),
]

PATCH_NAMES = {
    "decoy_phantom_plane": "Decoy: phantom aircraft",
    "cloak_hide_plane": "Cloak: on the aircraft",
    "vicinity_cloak": "Vicinity cloak: beside the aircraft",
    "control_grey": "Control: plain grey",
    "control_random_noise": "Control: random noise",
}

CLASS_COLOURS = {
    "plane": QColor(255, 214, 0), "helicopter": QColor(255, 120, 40), "large vehicle": QColor(0, 220, 255),
    "small vehicle": QColor(0, 180, 255), "ship": QColor(80, 255, 120), "storage tank": QColor(255, 90, 200),
}


def to_qimage(arr: np.ndarray) -> QImage:
    arr = np.ascontiguousarray(arr)
    h, w = arr.shape[:2]
    fmt = QImage.Format_RGBA8888 if arr.shape[2] == 4 else QImage.Format_RGB888
    return QImage(arr.data, w, h, arr.strides[0], fmt).copy()


def load_rgb(path: str) -> np.ndarray:
    im = Image.open(path)
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, (0, 0, 0, 255))
        im = Image.alpha_composite(bg, im)
    return np.asarray(im.convert("RGB")).copy()


def heat_to_rgba(h: np.ndarray) -> np.ndarray:
    """Plane-score map (0..1) -> translucent yellow/red overlay."""
    a = np.clip((h - 0.02) * 2.2, 0, 0.8)
    rgba = np.zeros(h.shape + (4,), np.uint8)
    rgba[..., 0] = 255
    rgba[..., 1] = np.clip(255 * (1 - h * 1.2), 0, 255).astype(np.uint8)
    rgba[..., 3] = (a * 255).astype(np.uint8)
    return rgba


def confidence_word(scores):
    if not scores:
        return "—"
    m = float(np.mean(scores))
    return "HIGH" if m >= 0.75 else "MEDIUM" if m >= 0.5 else "LOW"


# --------------------------------------------------------------------------- detection worker
class DetectWorker(QObject):
    loaded = Signal(str, float)
    done = Signal(int, list, object, float)
    crosschecked = Signal(dict)
    failed = Signal(str)

    def __init__(self):
        super().__init__()
        self.cache = {}
        self.det = None

    def _get(self, fname):
        if fname not in self.cache:
            self.cache[fname] = Detector(os.path.join(MODEL_DIR, fname))
        return self.cache[fname]

    def load(self, fname):
        try:
            t = time.time()
            self.det = self._get(fname)
            self.loaded.emit(fname, time.time() - t)
        except Exception as e:  # pragma: no cover - shown to the user
            self.failed.emit(f"Could not load {fname}: {e}")

    def run(self, rev, img, conf, heat):
        if self.det is None:
            return
        try:
            t = time.time()
            if heat:
                dets, hm = self.det(img, conf=conf, heat=True)
            else:
                dets, hm = self.det(img, conf=conf), None
            self.done.emit(rev, dets, hm, time.time() - t)
        except Exception as e:  # pragma: no cover
            self.failed.emit(f"Detection failed: {e}")

    def crosscheck(self, img, conf):
        try:
            out = {}
            for _, fname, short in MODELS:
                out[short] = sum(d.label == "plane" for d in self._get(fname)(img, conf=conf))
            self.crosschecked.emit(out)
        except Exception as e:  # pragma: no cover
            self.failed.emit(f"Cross-check failed: {e}")


# --------------------------------------------------------------------------- canvas
class Canvas(QWidget):
    cursorInfo = Signal(str)
    floatMoved = Signal()
    liftRequested = Signal()

    def __init__(self, editor):
        super().__init__()
        self.ed = editor
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMinimumSize(400, 300)
        self.qimg: QImage | None = None
        self.heat_qimg: QImage | None = None
        self.orig_qimg: QImage | None = None
        self.show_original = False
        self.zoom = 1.0
        self.origin = QPointF(0, 0)
        self.tool = "select"
        self._drag = None
        self._space = False
        self.ants = 0
        t = QTimer(self)
        t.timeout.connect(self._tick)
        t.start(150)

    def _tick(self):
        if self.ed.sel is not None or self.ed.floating is not None:
            self.ants = (self.ants + 1) % 8
            self.update()

    def to_img(self, p: QPointF) -> QPointF:
        return QPointF((p.x() - self.origin.x()) / self.zoom, (p.y() - self.origin.y()) / self.zoom)

    def to_wid(self, x: float, y: float) -> QPointF:
        return QPointF(x * self.zoom + self.origin.x(), y * self.zoom + self.origin.y())

    def set_image(self, qimg: QImage, refit=False):
        self.qimg = qimg
        if refit:
            self.fit()
        self.update()

    def fit(self):
        if self.qimg is None:
            return
        w, h = self.qimg.width(), self.qimg.height()
        self.zoom = max(0.05, min((self.width() - 20) / w, (self.height() - 20) / h))
        self.origin = QPointF((self.width() - w * self.zoom) / 2, (self.height() - h * self.zoom) / 2)
        self.update()
        self.ed.update_status_zoom()

    def set_zoom(self, z: float, anchor: QPointF | None = None):
        z = max(0.05, min(16.0, z))
        if anchor is None:
            anchor = QPointF(self.width() / 2, self.height() / 2)
        ip = self.to_img(anchor)
        self.zoom = z
        self.origin = QPointF(anchor.x() - ip.x() * z, anchor.y() - ip.y() * z)
        self.update()
        self.ed.update_status_zoom()

    # ---- painting
    def _draw_boxes(self, p, items):
        p.setRenderHint(QPainter.Antialiasing, True)
        f = QFont(self.font())
        f.setPointSize(8)
        f.setBold(True)
        p.setFont(f)
        for d, kind in items:  # kind: "now", "new", "missing"
            col = QColor(255, 60, 60) if kind == "missing" else CLASS_COLOURS.get(d.label, QColor(200, 200, 255))
            poly = QPolygonF([self.to_wid(x, y) for x, y in d.corners()])
            p.setPen(QPen(col, 2, Qt.DashLine if kind == "missing" else Qt.SolidLine))
            p.setBrush(Qt.NoBrush)
            p.drawPolygon(poly)
            top = min(poly, key=lambda q: q.y())
            txt = {"missing": f"MISSING {d.label}", "new": f"NEW {d.label} {d.score:.2f}"}.get(
                kind, f"{d.label} {d.score:.2f}")
            tw = p.fontMetrics().horizontalAdvance(txt) + 6
            r = QRectF(top.x() - tw / 2, top.y() - 16, tw, 14)
            p.fillRect(r, QColor(0, 0, 0, 170))
            p.setPen(col)
            p.drawText(r, Qt.AlignCenter, txt)
        p.setRenderHint(QPainter.Antialiasing, False)

    def paintEvent(self, _):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(40, 40, 40))
        if self.qimg is None:
            p.setPen(QColor(160, 160, 160))
            f = QFont(self.font())
            f.setPointSize(12)
            p.setFont(f)
            p.drawText(self.rect(), Qt.AlignCenter,
                       "①  Choose a detection model and click Load model\n\n"
                       "②  Double-click an image in the Images list\n\n"
                       "③  Click Run detection")
            return
        img = self.orig_qimg if (self.show_original and self.orig_qimg is not None) else self.qimg
        w, h = img.width(), img.height()
        target = QRectF(self.origin.x(), self.origin.y(), w * self.zoom, h * self.zoom)
        p.setRenderHint(QPainter.SmoothPixmapTransform, self.zoom < 2)
        p.drawImage(target, img)

        if self.show_original:
            if self.ed.show_boxes and self.ed.orig_dets_now():
                self._draw_boxes(p, [(d, "now") for d in self.ed.orig_dets_now()])
            p.fillRect(QRectF(10, 10, 250, 26), QColor(0, 0, 0, 190))
            p.setPen(QColor(255, 255, 255))
            p.drawText(QRectF(10, 10, 250, 26), Qt.AlignCenter, "ORIGINAL IMAGE (release to return)")
            return

        if self.ed.show_heat and self.heat_qimg is not None:
            p.drawImage(target, self.heat_qimg)
        if self.ed.show_boxes:
            items = [(d, "missing") for d in self.ed.missing]
            items += [(d, "new" if d in self.ed.new else "now") for d in self.ed.dets]
            if items:
                self._draw_boxes(p, items)

        def ants_rect(r: QRectF):
            p.setBrush(Qt.NoBrush)
            p.setPen(QPen(QColor(0, 0, 0), 1))
            p.drawRect(r)
            pen = QPen(QColor(255, 255, 255), 1, Qt.CustomDashLine)
            pen.setDashPattern([4, 4])
            pen.setDashOffset(self.ants)
            p.setPen(pen)
            p.drawRect(r)

        if self.ed.sel is not None:
            x0, y0, x1, y1 = self.ed.sel
            ants_rect(QRectF(self.to_wid(x0, y0), self.to_wid(x1, y1)))
        if self.ed.floating is not None:
            x0, y0, x1, y1 = self.ed.floating_bounds()
            r = QRectF(self.to_wid(x0, y0), self.to_wid(x1, y1))
            ants_rect(r)
            p.setPen(QPen(QColor(255, 170, 0), 1))
            p.drawRect(r.adjusted(-2, -2, 2, 2))

    # ---- interaction
    def wheelEvent(self, e):
        self.set_zoom(self.zoom * (1.15 if e.angleDelta().y() > 0 else 1 / 1.15), e.position())

    def keyPressEvent(self, e):
        if e.isAutoRepeat():
            return
        if e.key() == Qt.Key_Space:
            self._space = True
            self.setCursor(Qt.OpenHandCursor)
        elif e.key() == Qt.Key_O:
            self.ed.set_show_original(True)
        else:
            super().keyPressEvent(e)

    def keyReleaseEvent(self, e):
        if e.isAutoRepeat():
            return
        if e.key() == Qt.Key_Space:
            self._space = False
            self._apply_cursor()
        elif e.key() == Qt.Key_O:
            self.ed.set_show_original(False)
        else:
            super().keyReleaseEvent(e)

    def _apply_cursor(self):
        self.setCursor({"select": Qt.CrossCursor, "move": Qt.SizeAllCursor, "pan": Qt.OpenHandCursor}[self.tool])

    def set_tool(self, tool):
        self.tool = tool
        self._apply_cursor()

    def _in_floating(self, ip):
        if self.ed.floating is None:
            return False
        x0, y0, x1, y1 = self.ed.floating_bounds()
        return x0 <= ip.x() <= x1 and y0 <= ip.y() <= y1

    def _in_sel(self, ip):
        if self.ed.sel is None:
            return False
        x0, y0, x1, y1 = self.ed.sel
        return x0 <= ip.x() <= x1 and y0 <= ip.y() <= y1

    def mousePressEvent(self, e):
        if self.qimg is None:
            return
        pos = e.position()
        ip = self.to_img(pos)
        if e.button() == Qt.MiddleButton or self._space or (e.button() == Qt.LeftButton and self.tool == "pan"):
            self._drag = ("pan", pos, QPointF(self.origin))
            self.setCursor(Qt.ClosedHandCursor)
            return
        if e.button() != Qt.LeftButton:
            return
        if self._in_floating(ip):
            fl = self.ed.floating
            self._drag = ("float", ip, (fl["cx"], fl["cy"]))
            return
        if self.tool == "move" and self._in_sel(ip):
            self.liftRequested.emit()
            fl = self.ed.floating
            if fl is not None:
                self._drag = ("float", ip, (fl["cx"], fl["cy"]))
            return
        if self.ed.floating is not None:
            self.ed.anchor()
        if self.tool == "select":
            self._drag = ("select", ip, None)
            self.ed.set_selection(None)

    def mouseMoveEvent(self, e):
        pos = e.position()
        ip = self.to_img(pos)
        self.cursorInfo.emit(self.ed.pixel_info(ip))
        if self._drag is None:
            if self.tool != "pan" and not self._space:
                self.setCursor(Qt.SizeAllCursor if self._in_floating(ip) else
                               {"select": Qt.CrossCursor, "move": Qt.SizeAllCursor}[self.tool])
            return
        kind, start, extra = self._drag
        if kind == "pan":
            self.origin = extra + (pos - start)
            self.update()
        elif kind == "float":
            fl = self.ed.floating
            fl["cx"] = extra[0] + ip.x() - start.x()
            fl["cy"] = extra[1] + ip.y() - start.y()
            self.floatMoved.emit()
        elif kind == "select":
            self.ed.set_selection(self.ed.clamp_rect(start.x(), start.y(), ip.x(), ip.y()), live=True)
            self.update()

    def mouseReleaseEvent(self, e):
        if self._drag is None:
            return
        kind = self._drag[0]
        self._drag = None
        if kind == "pan":
            self._apply_cursor()
        elif kind == "select":
            s = self.ed.sel
            self.ed.set_selection(None if s is not None and (s[2] - s[0] < 2 or s[3] - s[1] < 2) else s)
        elif kind == "float":
            self.ed.changed()

    def resizeEvent(self, e):
        if self.qimg is not None and e.oldSize().width() > 0:
            self.origin += QPointF((e.size().width() - e.oldSize().width()) / 2,
                                   (e.size().height() - e.oldSize().height()) / 2)
        super().resizeEvent(e)


# --------------------------------------------------------------------------- small widgets
class LabeledSlider(QWidget):
    valueChanged = Signal(float)

    def __init__(self, label, lo, hi, default, decimals=2, suffix=""):
        super().__init__()
        self.lo, self.hi, self.default, self.dec, self.suffix = lo, hi, default, decimals, suffix
        self.steps = 200
        g = QGridLayout(self)
        g.setContentsMargins(0, 0, 0, 0)
        g.setVerticalSpacing(1)
        self.name = QLabel(label)
        self.val = QLabel()
        self.val.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.val.setMinimumWidth(52)
        self.s = QSlider(Qt.Horizontal)
        self.s.setRange(0, self.steps)
        self.s.valueChanged.connect(self._changed)
        self.s.setToolTip("Double-click the label to reset")
        g.addWidget(self.name, 0, 0)
        g.addWidget(self.val, 0, 1)
        g.addWidget(self.s, 1, 0, 1, 2)
        self.setValue(default)
        self.name.mouseDoubleClickEvent = lambda _e: self.setValue(self.default, emit=True)

    def value(self) -> float:
        return self.lo + (self.hi - self.lo) * self.s.value() / self.steps

    def setValue(self, v, emit=False):
        self.s.blockSignals(not emit)
        self.s.setValue(round((v - self.lo) / (self.hi - self.lo) * self.steps))
        self.s.blockSignals(False)
        self.val.setText(f"{self.value():.{self.dec}f}{self.suffix}")

    def _changed(self, _):
        self.val.setText(f"{self.value():.{self.dec}f}{self.suffix}")
        self.valueChanged.emit(self.value())


def section(title):
    lab = QLabel(title.upper())
    lab.setObjectName("section")
    return lab


def step_title(n, title):
    lab = QLabel(f"<span style='color:#ffd600'>{n}</span>&nbsp;&nbsp;{title.upper()}")
    lab.setObjectName("step")
    return lab


def hline():
    f = QFrame()
    f.setFrameShape(QFrame.HLine)
    f.setObjectName("rule")
    return f


def scrolled(w, min_width):
    sa = QScrollArea()
    sa.setWidget(w)
    sa.setWidgetResizable(True)
    sa.setFrameShape(QFrame.NoFrame)
    sa.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
    sa.setMinimumWidth(min_width)
    return sa


# --------------------------------------------------------------------------- main window
class Editor(QMainWindow):
    request_load = Signal(str)
    request_detect = Signal(int, object, float, bool)
    request_crosscheck = Signal(object, float)

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Perception Lab")
        self.resize(1500, 900)
        self.path = None
        self.base: np.ndarray | None = None
        self.original: np.ndarray | None = None
        self.sel = None
        self.adj = imageops.defaults()
        self.floating = None
        self.clipboard = None
        self.undo_stack, self.redo_stack = [], []
        self.modified = False
        self.dets, self.missing, self.new = [], [], []
        self.orig_all = None
        self.heat = None
        self.cross = None
        self.show_boxes = True
        self.show_heat = False
        self.rev = 0
        self.valid_from = 0  # ignore detection results older than this (image or model changed)
        self.det_busy = False
        self.det_pending = False
        self.has_run = False
        self.seed = 0
        self.loaded_model = None  # file name
        self.prev_pass = False  # True when a case is open: the reference is the earlier pass, not the original
        self.run_meta = {}  # rev -> (image sha, edited, threshold) of the image sent to the model
        self.last_run = None  # dict describing the last completed run (for the card and the log)
        self.cases = {}
        try:
            with open(os.path.join(CASE_DIR, "cases.json"), encoding="utf8") as f:
                self.cases = json.load(f)
        except Exception:
            pass
        self._composite_cache = None
        self.truth = {}
        try:
            with open(os.path.join(DATASET_DIR, "ground_truth.json"), encoding="utf8") as f:
                self.truth = json.load(f)
        except Exception:
            pass

        self.canvas = Canvas(self)
        self.setCentralWidget(self.canvas)
        self.canvas.cursorInfo.connect(lambda s: self.st_pos.setText(s))
        self.canvas.floatMoved.connect(self.refresh)
        self.canvas.liftRequested.connect(self.lift_selection)

        self._build_status()
        self._build_menus()
        self._build_left()
        self._build_right()
        self._start_worker()
        self.set_tool("select")
        self.populate_lists()
        self.detect_timer = QTimer(self)
        self.detect_timer.setSingleShot(True)
        self.detect_timer.timeout.connect(self.run_detection)
        self.update_flow()

    # ---------------------------------------------------------------- UI construction
    def _build_menus(self):
        mb = self.menuBar()

        def act(menu, text, slot, key=None):
            a = QAction(text, self)
            if key:
                a.setShortcut(QKeySequence(key))
            a.triggered.connect(slot)
            menu.addAction(a)
            return a

        m = mb.addMenu("&File")
        act(m, "&Open Image...", self.open_dialog, QKeySequence.Open)
        act(m, "Open &Folder...", self.open_folder)
        act(m, "Paste Image from &File...", self.paste_from_file, "Ctrl+Shift+V")
        m.addSeparator()
        act(m, "&Save As...", self.save_as, "Ctrl+S")
        act(m, "&Revert to Original", self.revert)
        m.addSeparator()
        act(m, "Open Run &Log Folder", self.open_run_log)
        m.addSeparator()
        act(m, "&Quit", self.close, "Ctrl+Q")

        m = mb.addMenu("&Edit")
        act(m, "&Undo", self.undo, QKeySequence.Undo)
        act(m, "&Redo", self.redo, "Ctrl+Y")
        m.addSeparator()
        act(m, "&Copy", self.copy, QKeySequence.Copy)
        act(m, "&Paste", self.paste, QKeySequence.Paste)
        act(m, "&Anchor / Apply", self.anchor, "Return")
        act(m, "&Erase Selection (fill from edges)", self.erase, "Delete")

        m = mb.addMenu("&Select")
        act(m, "&All", self.select_all, "Ctrl+A")
        act(m, "&None", self.select_none, "Ctrl+Shift+A")

        m = mb.addMenu("&View")
        act(m, "Zoom &In", lambda: self.canvas.set_zoom(self.canvas.zoom * 1.25), "Ctrl+=")
        act(m, "Zoom &Out", lambda: self.canvas.set_zoom(self.canvas.zoom / 1.25), "Ctrl+-")
        act(m, "&Fit Image in Window", self.canvas.fit, "Ctrl+0")
        act(m, "&Actual Size (100%)", lambda: self.canvas.set_zoom(1.0), "Ctrl+1")
        m.addSeparator()
        act(m, "Toggle Detection &Boxes", lambda: self.box_cb.toggle(), "B")
        act(m, "Toggle AI &Vision Heat Map", lambda: self.heat_cb.toggle(), "V")

        m = mb.addMenu("&Detect")
        act(m, "&Load Selected Model", self.load_model)
        act(m, "&Run Detection", self.run_detection, "D")
        act(m, "&Cross-check with All Models", self.crosscheck)

        m = mb.addMenu("&Help")
        act(m, "&Shortcuts", self.show_help, "F1")

        self.addAction(QAction(self, shortcut=QKeySequence("Escape"), triggered=self.escape))
        for k, key in (("select", "R"), ("move", "M"), ("pan", "H")):
            self.addAction(QAction(self, shortcut=QKeySequence(key), triggered=lambda _=False, t=k: self.set_tool(t)))

    def _dock(self, title, widget, area):
        d = QDockWidget(title, self)
        d.setWidget(widget)
        d.setFeatures(QDockWidget.DockWidgetMovable | QDockWidget.DockWidgetFloatable)
        self.addDockWidget(area, d)
        return d

    def _build_left(self):
        """Toolbox + tool options (editing), GIMP style."""
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(8, 6, 8, 6)
        v.setSpacing(5)
        v.addWidget(section("Tools"))
        row = QHBoxLayout()
        row.setSpacing(2)
        self.tool_group = QButtonGroup(self)
        self.tool_buttons = {}
        for key, text, tip in (("select", "Select", "Rectangle select (R)"),
                               ("move", "Move", "Drag a pasted piece; drag a selection to copy it (M)"),
                               ("pan", "Pan", "Pan the view (H), or hold Space / middle mouse")):
            b = QToolButton()
            b.setText(text)
            b.setToolTip(tip)
            b.setCheckable(True)
            b.setMinimumWidth(62)
            b.clicked.connect(lambda _=False, k=key: self.set_tool(k))
            self.tool_group.addButton(b)
            self.tool_buttons[key] = b
            row.addWidget(b)
        row.addStretch()
        v.addLayout(row)

        v.addWidget(hline())
        v.addWidget(section("Image conditions"))
        self.target_lbl = QLabel()
        self.target_lbl.setObjectName("hint")
        v.addWidget(self.target_lbl)
        self.sliders = {}
        for key, lo, hi, d, label in imageops.ADJUSTMENTS:
            s = LabeledSlider(label, lo, hi, d)
            s.valueChanged.connect(lambda val, k=key: self.on_adjust(k, val))
            self.sliders[key] = s
            v.addWidget(s)
        r = QHBoxLayout()
        b = QPushButton("Apply")
        b.setToolTip("Bake the slider values into the image (Enter)")
        b.clicked.connect(self.anchor)
        r.addWidget(b)
        b = QPushButton("Reset")
        b.setToolTip("Put all sliders back to zero")
        b.clicked.connect(self.reset_sliders)
        r.addWidget(b)
        v.addLayout(r)

        v.addWidget(hline())
        v.addWidget(section("Selection"))
        g = QGridLayout()
        g.setSpacing(3)
        for i, (text, slot, tip) in enumerate((
                ("Copy", self.copy, "Ctrl+C"), ("Paste", self.paste, "Ctrl+V, then drag the piece"),
                ("Erase", self.erase, "Delete: fill the selection from its surroundings"),
                ("Select none", self.select_none, "Ctrl+Shift+A"))):
            b = QPushButton(text)
            b.setToolTip(tip)
            b.clicked.connect(slot)
            g.addWidget(b, i // 2, i % 2)
        v.addLayout(g)

        v.addWidget(hline())
        v.addWidget(section("Pasted piece"))
        self.scale_s = LabeledSlider("Scale", 0.1, 4.0, 1.0, 2, "×")
        self.scale_s.valueChanged.connect(lambda x: self.on_float("scale", x))
        self.rot_s = LabeledSlider("Rotate", -180, 180, 0, 0, "°")
        self.rot_s.valueChanged.connect(lambda x: self.on_float("angle", x))
        v.addWidget(self.scale_s)
        v.addWidget(self.rot_s)
        r = QHBoxLayout()
        self.b_flip = QPushButton("Flip")
        self.b_flip.clicked.connect(self.flip_floating)
        self.b_anchor = QPushButton("Anchor")
        self.b_anchor.setToolTip("Drop the piece into the image (Enter)")
        self.b_anchor.clicked.connect(self.anchor)
        r.addWidget(self.b_flip)
        r.addWidget(self.b_anchor)
        v.addLayout(r)
        self.float_widgets = [self.scale_s, self.rot_s, self.b_flip, self.b_anchor]
        v.addStretch()
        self._dock("Toolbox", scrolled(w, 290), Qt.LeftDockWidgetArea)

    def _build_right(self):
        """Detection workflow (top) and image / patch browser (bottom)."""
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(8, 6, 8, 6)
        v.setSpacing(5)

        v.addWidget(step_title("1", "Detection model"))
        self.model_combo = QComboBox()
        for label, fname, _ in MODELS:
            self.model_combo.addItem(label, fname)
        self.model_combo.setCurrentIndex(1)
        self.model_combo.currentIndexChanged.connect(lambda _: self.update_flow())
        v.addWidget(self.model_combo)
        r = QHBoxLayout()
        self.b_load = QPushButton("Load model")
        self.b_load.setObjectName("primary")
        self.b_load.clicked.connect(self.load_model)
        r.addWidget(self.b_load)
        self.model_state = QLabel("not loaded")
        self.model_state.setObjectName("hint")
        r.addWidget(self.model_state, 1)
        v.addLayout(r)

        v.addWidget(step_title("2", "Image"))
        self.image_state = QLabel("Double-click an image in the list below")
        self.image_state.setObjectName("hint")
        self.image_state.setWordWrap(True)
        v.addWidget(self.image_state)

        v.addWidget(step_title("3", "Run detection"))
        self.conf_s = LabeledSlider("Confidence threshold", 0.05, 0.95, 0.25)
        self.conf_s.valueChanged.connect(lambda _: self.schedule_detect(150, force=True))
        v.addWidget(self.conf_s)
        self.b_run = QPushButton("Run detection")
        self.b_run.setObjectName("run")
        self.b_run.clicked.connect(self.run_detection)
        v.addWidget(self.b_run)
        g = QGridLayout()
        g.setSpacing(2)
        self.live_cb = QCheckBox("Re-run after each edit")
        self.live_cb.toggled.connect(lambda on: on and self.schedule_detect(0))
        self.box_cb = QCheckBox("Boxes (B)")
        self.box_cb.setChecked(True)
        self.box_cb.toggled.connect(self.set_show_boxes)
        self.heat_cb = QCheckBox("AI vision heat map (V)")
        self.heat_cb.setToolTip("Colour every place by how strongly the model thinks 'aircraft' is there")
        self.heat_cb.toggled.connect(self.set_show_heat)
        g.addWidget(self.live_cb, 0, 0, 1, 2)
        g.addWidget(self.box_cb, 1, 0)
        g.addWidget(self.heat_cb, 1, 1)
        v.addLayout(g)
        r = QHBoxLayout()
        self.b_orig = QPushButton("Hold: original")
        self.b_orig.setToolTip("Hold to see the untouched original and what the model found in it (or hold O)")
        self.b_orig.pressed.connect(lambda: self.set_show_original(True))
        self.b_orig.released.connect(lambda: self.set_show_original(False))
        self.b_cross = QPushButton("Cross-check models")
        self.b_cross.setToolTip("Run all three models on the current image and compare their aircraft counts")
        self.b_cross.clicked.connect(self.crosscheck)
        r.addWidget(self.b_orig)
        r.addWidget(self.b_cross)
        v.addLayout(r)

        v.addWidget(hline())
        v.addWidget(section("AI imagery assessment"))
        self.report = QLabel()
        self.report.setObjectName("report")
        self.report.setTextFormat(Qt.RichText)
        self.report.setWordWrap(True)
        self.report.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        self.report.setMinimumHeight(150)
        v.addWidget(self.report)
        self.det_list = QListWidget()
        self.det_list.setMinimumHeight(70)
        v.addWidget(self.det_list, 1)
        top = scrolled(w, 330)

        self.tabs = QTabWidget()
        self.img_list = QListWidget()
        self.img_list.setIconSize(QSize(72, 40))
        self.img_list.itemActivated.connect(lambda it: self.open_path(it.data(Qt.UserRole)))
        self.img_list.setToolTip("Double-click to open")
        self.patch_list = QListWidget()
        self.patch_list.setIconSize(QSize(40, 40))
        self.patch_list.itemActivated.connect(lambda it: self.paste_file(it.data(Qt.UserRole)))
        self.patch_list.setToolTip("Double-click to paste onto the image, then drag it into place")
        for lst in (self.img_list, self.patch_list):
            lst.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
            lst.setTextElideMode(Qt.ElideRight)
        self.case_list = QListWidget()
        self.case_list.setIconSize(QSize(72, 40))
        self.case_list.itemActivated.connect(lambda it: self.open_path(it.data(Qt.UserRole)))
        self.case_list.setToolTip("Double-click to open a case (Part 3)")
        self.case_list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.tabs.addTab(self.img_list, "Images")
        self.tabs.addTab(self.patch_list, "Patches")
        self.tabs.addTab(self.case_list, "Cases")

        split = QSplitter(Qt.Vertical)
        split.addWidget(top)
        split.addWidget(self.tabs)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 2)
        split.setMinimumWidth(330)
        self._dock("Detection", split, Qt.RightDockWidgetArea)

    def _build_status(self):
        sb = self.statusBar()
        self.st_msg = QLabel("")
        self.st_pos = QLabel("")
        self.st_sel = QLabel("")
        self.st_zoom = QLabel("")
        sb.addWidget(self.st_msg, 1)
        for lab in (self.st_pos, self.st_sel, self.st_zoom):
            lab.setMinimumWidth(110)
            sb.addPermanentWidget(lab)

    def _start_worker(self):
        self.thread = QThread(self)
        self.worker = DetectWorker()
        self.worker.moveToThread(self.thread)
        self.worker.loaded.connect(self.on_loaded)
        self.worker.failed.connect(self.on_det_failed)
        self.worker.done.connect(self.on_det_done)
        self.worker.crosschecked.connect(self.on_crosscheck)
        self.request_load.connect(self.worker.load)
        self.request_detect.connect(self.worker.run)
        self.request_crosscheck.connect(self.worker.crosscheck)
        self.thread.start()
        self.msg("Step 1: choose a detection model and click Load model")

    def populate_lists(self, folder=DATASET_DIR):
        self.img_list.clear()
        if os.path.isdir(folder):
            for f in sorted(os.listdir(folder)):
                if f.lower().endswith(IMAGE_EXT):
                    p = os.path.join(folder, f)
                    it = QListWidgetItem(os.path.splitext(f)[0])
                    it.setData(Qt.UserRole, p)
                    it.setToolTip(p)
                    it.setIcon(self._thumb(p, 72, 40))
                    self.img_list.addItem(it)
        self.patch_list.clear()
        if os.path.isdir(PATCH_DIR):
            files = sorted(f for f in os.listdir(PATCH_DIR) if f.lower().endswith(IMAGE_EXT))
            files.sort(key=lambda f: f.startswith("control"))  # controls last
            for f in files:
                p = os.path.join(PATCH_DIR, f)
                stem = os.path.splitext(f)[0]
                it = QListWidgetItem(PATCH_NAMES.get(stem, stem.replace("_", " ")))
                it.setData(Qt.UserRole, p)
                it.setIcon(self._thumb(p, 40, 40))
                self.patch_list.addItem(it)

        self.case_list.clear()
        for f in sorted(self.cases):
            p = os.path.join(CASE_DIR, f)
            if os.path.exists(p):
                it = QListWidgetItem(self.cases[f]["title"])
                it.setData(Qt.UserRole, p)
                it.setIcon(self._thumb(p, 72, 40))
                self.case_list.addItem(it)

    @staticmethod
    def _thumb(path, w, h):
        try:
            im = Image.open(path).convert("RGB")
            im.thumbnail((w * 2, h * 2))
            return QIcon(QPixmap.fromImage(to_qimage(np.asarray(im))))
        except Exception:
            return QIcon()

    # ---------------------------------------------------------------- workflow state
    def msg(self, text):
        self.st_msg.setText(text)

    def selected_model(self):
        return self.model_combo.currentData()

    def model_short(self, fname=None):
        fname = fname or self.loaded_model
        return next((s for _, f, s in MODELS if f == fname), fname or "—")

    def update_flow(self):
        loaded_ok = self.loaded_model is not None and self.loaded_model == self.selected_model()
        if self.loaded_model is None:
            self.model_state.setText("not loaded")
        elif loaded_ok:
            self.model_state.setText(f"✔ {self.model_short()} loaded")
        else:
            self.model_state.setText(f"{self.model_short()} loaded; click Load to switch")
        self.b_load.setEnabled(not loaded_ok)
        self.b_load.setObjectName("primary" if not loaded_ok else "")
        can_run = loaded_ok and self.base is not None
        self.b_run.setEnabled(can_run)
        self.b_run.setObjectName("run" if can_run else "")
        for b in (self.b_load, self.b_run):
            b.style().unpolish(b)
            b.style().polish(b)
        self.b_cross.setEnabled(can_run and self.has_run)
        self.b_orig.setEnabled(self.base is not None)
        if self.base is None:
            self.b_run.setToolTip("Open an image first")
        elif not loaded_ok:
            self.b_run.setToolTip("Load the selected model first")
        else:
            self.b_run.setToolTip("Run the loaded model on the image exactly as it looks now (D)")
        self.update_report()

    def load_model(self):
        fname = self.selected_model()
        self.model_state.setText("loading …")
        self.b_load.setEnabled(False)
        self.msg(f"Loading {self.model_short(fname)} …")
        self.request_load.emit(fname)

    def on_loaded(self, fname, secs):
        self.loaded_model = fname
        size = os.path.getsize(os.path.join(MODEL_DIR, fname)) / 1e6
        self.msg(f"{self.model_short(fname)} loaded in {secs:.1f}s ({size:.0f} MB, 15 classes, trained on DOTA "
                 "aerial imagery)." + ("  Now open an image." if self.base is None else "  Click Run detection."))
        self.invalidate_results()
        self.update_flow()

    def invalidate_results(self):
        """Image or model changed: drop old results and anything still in flight."""
        if hasattr(self, "detect_timer"):
            self.detect_timer.stop()
        self.valid_from = self.rev + 1
        self.det_pending = False
        self.dets, self.missing, self.new, self.heat, self.cross = [], [], [], None, None
        self.orig_all = None
        self.has_run = False
        self.last_run = None
        self.det_list.clear()
        self.canvas.heat_qimg = None
        self.canvas.update()

    # ---------------------------------------------------------------- misc helpers
    def update_status_zoom(self):
        self.st_zoom.setText(f"{self.canvas.zoom * 100:.0f}%")

    def set_tool(self, tool):
        self.canvas.set_tool(tool)
        self.tool_buttons[tool].setChecked(True)

    def clamp_rect(self, ax, ay, bx, by):
        h, w = self.base.shape[:2]
        x0, x1 = sorted((int(round(ax)), int(round(bx))))
        y0, y1 = sorted((int(round(ay)), int(round(by))))
        return max(0, x0), max(0, y0), min(w, x1), min(h, y1)

    def pixel_info(self, ip):
        if self.base is None:
            return ""
        x, y = int(ip.x()), int(ip.y())
        h, w = self.base.shape[:2]
        if 0 <= x < w and 0 <= y < h:
            r, g, b = self.composite()[y, x]
            extra = f"   AI {self.heat[y, x]:.2f}" if self.heat is not None and self.show_heat else ""
            return f"{x}, {y}   RGB {r} {g} {b}{extra}"
        return f"{x}, {y}"

    def target_name(self):
        if self.floating is not None:
            return "pasted piece"
        if self.sel is not None:
            return "selection"
        return "whole image"

    def update_panels(self):
        self.target_lbl.setText(f"Applies to: {self.target_name()}")
        for wdg in self.float_widgets:
            wdg.setEnabled(self.floating is not None)
        if self.sel is not None:
            x0, y0, x1, y1 = self.sel
            self.st_sel.setText(f"Sel {x1 - x0} × {y1 - y0}")
        elif self.floating is not None:
            x0, y0, x1, y1 = self.floating_bounds()
            self.st_sel.setText(f"Piece {x1 - x0:.0f} × {y1 - y0:.0f}")
        else:
            self.st_sel.setText("")
        self.update_status_zoom()

    # ---------------------------------------------------------------- compositing
    def floating_rgba(self):
        fl = self.floating
        if fl.get("rgba") is None:
            px = fl["pixels"]
            if fl["flip"]:
                px = px[:, ::-1]
            if not imageops.is_identity(self.adj):
                px = imageops.apply_adjustments(np.ascontiguousarray(px), self.adj, self.seed)
            fl["rgba"] = imageops.transform_floating(np.ascontiguousarray(px), fl["scale"], fl["angle"])
        return fl["rgba"]

    def floating_bounds(self):
        fl = self.floating
        h, w = self.floating_rgba().shape[:2]
        return fl["cx"] - w / 2, fl["cy"] - h / 2, fl["cx"] + w / 2, fl["cy"] + h / 2

    def composite(self) -> np.ndarray:
        if self._composite_cache is not None:
            return self._composite_cache
        img = self.base
        if self.floating is None and not imageops.is_identity(self.adj):
            if self.sel is not None:
                x0, y0, x1, y1 = self.sel
                img = img.copy()
                img[y0:y1, x0:x1] = imageops.apply_adjustments(np.ascontiguousarray(img[y0:y1, x0:x1]),
                                                               self.adj, self.seed)
            else:
                img = imageops.apply_adjustments(img, self.adj, self.seed)
        if self.floating is not None:
            img = imageops.paste_rgba(img, self.floating_rgba(), self.floating["cx"], self.floating["cy"])
        self._composite_cache = img
        return img

    def refresh(self, refit=False):
        self._composite_cache = None
        if self.base is None:
            return
        self.canvas.set_image(to_qimage(self.composite()), refit)
        self.update_panels()

    def changed(self):
        """Something visible changed: redraw, mark dirty, re-detect if wanted."""
        self.modified = True
        self.refresh()
        if self.has_run and self.live_cb.isChecked():
            self.schedule_detect(250)
        elif self.has_run:
            self.mark_stale()

    def mark_stale(self):
        if not self.dets and not self.missing:
            return
        self.dets, self.missing, self.new, self.heat = [], [], [], None
        self.canvas.heat_qimg = None
        self.det_list.clear()
        self.update_report(stale=True)
        self.canvas.update()

    def push_undo(self):
        self.undo_stack.append(self.base.copy())
        del self.undo_stack[:-25]
        self.redo_stack.clear()

    def pending(self):
        return self.floating is not None or not imageops.is_identity(self.adj)

    def commit(self):
        if self.base is None or not self.pending():
            return
        img = self.composite()
        self.push_undo()
        self.base = img.copy()
        self.floating = None
        self.adj = imageops.defaults()
        for k, s in self.sliders.items():
            s.setValue(self.adj[k])
        self.scale_s.setValue(1.0)
        self.rot_s.setValue(0)
        self.seed += 1
        self._composite_cache = None

    # ---------------------------------------------------------------- files
    def confirm_discard(self):
        if not self.modified or self.base is None:
            return True
        r = QMessageBox.question(self, "Unsaved changes", "Discard the changes to the current image?",
                                 QMessageBox.Discard | QMessageBox.Cancel)
        return r == QMessageBox.Discard

    def open_dialog(self):
        p, _ = QFileDialog.getOpenFileName(self, "Open image", DATASET_DIR,
                                           "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp)")
        if p:
            self.open_path(p)

    def open_folder(self):
        d = QFileDialog.getExistingDirectory(self, "Open folder", DATASET_DIR)
        if d:
            self.populate_lists(d)
            self.tabs.setCurrentIndex(0)

    def open_path(self, p):
        if not self.confirm_discard():
            return
        try:
            img = load_rgb(p)
        except Exception as e:
            QMessageBox.warning(self, "Open", f"Could not open {p}\n{e}")
            return
        self.path = p
        self.base = img
        self.original = img.copy()
        self.prev_pass = False
        prev = os.path.join(os.path.dirname(p), "previous", os.path.basename(p))
        if os.path.exists(prev):
            try:
                pimg = load_rgb(prev)
                if pimg.shape == img.shape:
                    self.original = pimg
                    self.prev_pass = True
            except Exception:
                pass
        self.b_orig.setText("Hold: previous pass" if self.prev_pass else "Hold: original")
        self.canvas.orig_qimg = to_qimage(self.original)
        self.sel = None
        self.floating = None
        self.reset_sliders(redraw=False)
        self.undo_stack.clear()
        self.redo_stack.clear()
        self.modified = False
        self.invalidate_results()
        name = os.path.basename(p)
        self.setWindowTitle(f"Perception Lab — {name}  ({img.shape[1]}×{img.shape[0]})")
        t = self.truth.get(name)
        c = self.cases.get(name) if self.prev_pass else None
        if c:
            ctx = f"<br><span style='color:#a8a8a8'>{c['context']}</span>" if c.get("context") else ""
            self.image_state.setText(f"<b>{c['title']}</b>{ctx}<br><b>Question:</b> {c['question']}")
        else:
            self.image_state.setText(f"<b>{os.path.splitext(name)[0]}</b>" +
                                     (f"<br><span style='color:#a8a8a8'>{t['condition']}</span>" if t else ""))
        self.refresh(refit=True)
        self.update_flow()
        if self.loaded_model is None:
            self.msg("Image open. Now load a detection model (step 1).")
        else:
            self.msg("Image open. Click Run detection (step 3).")

    def revert(self):
        if self.path:
            self.modified = False
            self.open_path(self.path)

    def save_as(self):
        if self.base is None:
            return
        os.makedirs(SAVE_DIR, exist_ok=True)
        stem = os.path.splitext(os.path.basename(self.path or "image"))[0]
        p, _ = QFileDialog.getSaveFileName(self, "Save image as", os.path.join(SAVE_DIR, f"{stem}_edited.png"),
                                           "PNG (*.png);;JPEG (*.jpg)")
        if not p:
            return
        self.commit()
        im = Image.fromarray(self.base)
        if p.lower().endswith((".jpg", ".jpeg")):
            im.save(p, quality=92)
        else:
            im.save(p)
        self.modified = False
        self.refresh()
        self.msg(f"Saved {p}")

    # ---------------------------------------------------------------- editing
    def undo(self):
        if self.pending():
            self.cancel_pending()
            return
        if not self.undo_stack:
            return
        self.redo_stack.append(self.base)
        self.base = self.undo_stack.pop()
        self.changed()
        self.msg("Undo")

    def redo(self):
        if not self.redo_stack:
            return
        self.cancel_pending(redraw=False)
        self.undo_stack.append(self.base)
        self.base = self.redo_stack.pop()
        self.changed()
        self.msg("Redo")

    def cancel_pending(self, redraw=True):
        self.floating = None
        self.reset_sliders(redraw=False)
        if redraw:
            self.changed()

    def reset_sliders(self, redraw=True):
        self.adj = imageops.defaults()
        for k, s in self.sliders.items():
            s.setValue(self.adj[k])
        if self.floating is not None:
            self.floating["rgba"] = None
        if redraw and self.base is not None:
            self.changed()

    def on_adjust(self, key, val):
        if self.base is None:
            return
        self.adj[key] = val
        if self.floating is not None:
            self.floating["rgba"] = None
        self.changed()

    def set_selection(self, rect, live=False):
        if self.base is None:
            return
        if not live and rect != self.sel and self.floating is None and not imageops.is_identity(self.adj):
            self.commit()
        self.sel = rect
        self._composite_cache = None
        if live:
            self.update_panels()
        else:
            self.refresh()

    def select_all(self):
        if self.base is not None:
            self.anchor()
            h, w = self.base.shape[:2]
            self.set_selection((0, 0, w, h))

    def select_none(self):
        self.set_selection(None)

    def escape(self):
        if self.floating is not None:
            self.floating = None
            self.changed()
            self.msg("Paste cancelled")
        elif self.sel is not None:
            self.select_none()

    def copy(self):
        if self.base is None:
            return
        if self.floating is not None:
            self.clipboard = self.floating_rgba()[..., :3].copy()
        elif self.sel is not None:
            x0, y0, x1, y1 = self.sel
            self.clipboard = self.composite()[y0:y1, x0:x1].copy()
        else:
            self.msg("Draw a selection first, then Copy")
            return
        QApplication.clipboard().setImage(to_qimage(self.clipboard))
        h, w = self.clipboard.shape[:2]
        self.msg(f"Copied {w} × {h} px. Press Ctrl+V to paste, then drag it.")

    def _system_clipboard_pixels(self):
        qi = QApplication.clipboard().image()
        if qi.isNull():
            return None
        qi = qi.convertToFormat(QImage.Format_RGB888)
        arr = np.frombuffer(qi.constBits(), np.uint8, qi.sizeInBytes()).reshape(qi.height(), qi.bytesPerLine())
        return arr[:, :qi.width() * 3].reshape(qi.height(), qi.width(), 3).copy()

    def paste(self):
        px = self.clipboard if self.clipboard is not None else self._system_clipboard_pixels()
        if px is None:
            self.msg("Nothing to paste. Select an area and press Copy first.")
            return
        self.start_floating(px)

    def paste_from_file(self):
        p, _ = QFileDialog.getOpenFileName(self, "Paste image from file", PATCH_DIR,
                                           "Images (*.png *.jpg *.jpeg *.bmp *.webp)")
        if p:
            self.paste_file(p)

    def paste_file(self, p):
        if self.base is None:
            self.msg("Open an image first")
            return
        self.start_floating(load_rgb(p))
        self.msg(f"Pasted {os.path.basename(p)}. Drag it into place, then press Enter to anchor.")

    def start_floating(self, px):
        if self.base is None:
            return
        self.commit()
        if self.sel is not None:
            x0, y0, x1, y1 = self.sel
            cx, cy = (x0 + x1) / 2 + 20, (y0 + y1) / 2 + 20
        else:
            c = self.canvas.to_img(QPointF(self.canvas.width() / 2, self.canvas.height() / 2))
            cx, cy = c.x(), c.y()
        self.sel = None
        self.floating = dict(pixels=px, scale=1.0, angle=0.0, flip=False, cx=cx, cy=cy, rgba=None)
        self.scale_s.setValue(1.0)
        self.rot_s.setValue(0)
        if self.canvas.tool == "pan":
            self.set_tool("move")
        self.changed()

    def lift_selection(self):
        if self.sel is None:
            return
        x0, y0, x1, y1 = self.sel
        px = self.composite()[y0:y1, x0:x1].copy()
        self.commit()
        self.sel = None
        self.floating = dict(pixels=px, scale=1.0, angle=0.0, flip=False, cx=(x0 + x1) / 2, cy=(y0 + y1) / 2,
                             rgba=None)
        self.scale_s.setValue(1.0)
        self.rot_s.setValue(0)
        self.changed()
        self.msg("Copy lifted. Drag it, then press Enter to anchor.")

    def on_float(self, key, val):
        if self.floating is None:
            return
        self.floating[key] = val
        self.floating["rgba"] = None
        self.changed()

    def flip_floating(self):
        if self.floating is not None:
            self.floating["flip"] = not self.floating["flip"]
            self.floating["rgba"] = None
            self.changed()

    def anchor(self):
        if self.pending():
            had_float = self.floating is not None
            self.commit()
            self.changed()
            self.msg("Pasted piece anchored" if had_float else "Adjustments applied")

    def erase(self):
        if self.base is None or self.sel is None:
            self.msg("Draw a selection around the object first")
            return
        self.commit()
        self.push_undo()
        self.base = imageops.fill_from_edges(self.base, *self.sel, seed=self.seed)
        self.changed()
        self.msg("Selection erased")

    # ---------------------------------------------------------------- detection
    def set_show_boxes(self, on):
        self.show_boxes = on
        self.canvas.update()

    def set_show_heat(self, on):
        self.show_heat = on
        if on and self.has_run and self.heat is None:
            self.schedule_detect(0, force=True)
        self.canvas.update()

    def set_show_original(self, on):
        if self.base is None:
            return
        self.canvas.show_original = on
        self.canvas.update()

    def orig_dets_now(self):
        if not self.orig_all:
            return []
        c = self.conf_s.value()
        return [d for d in self.orig_all if d.score >= c]

    def ready_to_run(self):
        return self.base is not None and self.loaded_model is not None and self.loaded_model == self.selected_model()

    def schedule_detect(self, ms, force=False):
        if self.ready_to_run() and self.has_run and (force or self.live_cb.isChecked()):
            self.detect_timer.start(ms)

    def run_detection(self):
        if not self.ready_to_run():
            self.msg("Load the selected model (step 1) and open an image (step 2) first.")
            return
        if self.det_busy:
            self.det_pending = True
            return
        self.det_busy = True
        self.b_run.setText("Detecting …")
        self.rev += 1
        if self.orig_all is None:
            # reference run on the untouched original, for change detection
            self.request_detect.emit(-self.rev, self.original.copy(), 0.05, False)
        self.msg(f"Running {self.model_short()} …")
        img = self.composite().copy()
        conf = round(self.conf_s.value(), 2)
        self.run_meta[self.rev] = (hashlib.sha256(img.tobytes()).hexdigest()[:12],
                                   self.modified or not imageops.is_identity(self.adj) or self.floating is not None,
                                   conf)
        self.request_detect.emit(self.rev, img, conf, self.show_heat)

    def on_det_done(self, rev, dets, heat, secs):
        if rev < 0:  # reference run on the original
            if -rev >= self.valid_from:
                self.orig_all = dets
            return
        self.det_busy = False
        self.b_run.setText("Run detection")
        if rev < self.valid_from:  # result for an image/model that is no longer shown
            if self.det_pending:
                self.det_pending = False
                self.run_detection()
            return
        if self.det_pending:
            self.det_pending = False
            self.run_detection()
            return
        self.has_run = True
        self.dets = dets
        self.record_run(rev, dets)
        self.heat = heat
        self.canvas.heat_qimg = to_qimage(heat_to_rgba(heat)) if heat is not None else None
        self.cross = None
        self.compare_with_original()
        self.det_list.clear()
        for d in self.missing:
            self.det_list.addItem(f"MISSING  {d.label:<14} was {d.score:.2f}")
        for d in dets:
            tag = "NEW  " if d in self.new else ""
            self.det_list.addItem(f"{tag}{d.label:<14} {d.score:.2f}   @ {d.cx:.0f}, {d.cy:.0f}")
        self.msg(f"{self.model_short()}: {len(dets)} objects in {secs:.2f}s")
        self.update_flow()
        self.canvas.update()

    def compare_with_original(self):
        self.missing, self.new = [], []
        if self.orig_all is None or not (self.modified or self.prev_pass):
            return
        ref = self.orig_dets_now()

        def match(a, pool):
            r = 0.5 * max(a.w, a.h)
            return any(b.label == a.label and (a.cx - b.cx) ** 2 + (a.cy - b.cy) ** 2 < r * r for b in pool)

        self.missing = [d for d in ref if not match(d, self.dets)]
        self.new = [d for d in self.dets if not match(d, self.orig_all)]

    def record_run(self, rev, dets):
        """Give the run a reproducible ID and append it to runs/run_log.csv."""
        sha, edited, conf = self.run_meta.pop(rev, ("?", self.modified, round(self.conf_s.value(), 2)))
        model = self.model_short()
        rid = hashlib.sha256(f"{sha}|{model}|{conf:.2f}".encode()).hexdigest()[:8].upper()
        planes = [d for d in dets if d.label == "plane"]
        self.last_run = {
            "time": time.strftime("%Y-%m-%d %H:%M:%S"), "kind": "detection", "run_id": f"{rid[:4]}-{rid[4:]}",
            "image": os.path.basename(self.path or ""), "image_sha": sha, "edited": "yes" if edited else "no",
            "model": model, "threshold": f"{conf:.2f}", "aircraft": len(planes),
            "other_objects": len(dets) - len(planes),
            "mean_score": f"{np.mean([d.score for d in planes]):.2f}" if planes else "", "crosscheck": ""}
        self.write_log(self.last_run)

    def write_log(self, row):
        try:
            os.makedirs(RUN_DIR, exist_ok=True)
            new = not os.path.exists(RUN_LOG)
            with open(RUN_LOG, "a", newline="", encoding="utf8") as f:
                w = csv.DictWriter(f, fieldnames=RUN_FIELDS)
                if new:
                    w.writeheader()
                w.writerow(row)
        except Exception as e:  # e.g. the file is open in Excel
            self.msg(f"Could not write the run log ({e}). Close run_log.csv if it is open.")

    def open_run_log(self):
        os.makedirs(RUN_DIR, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(RUN_DIR))

    def crosscheck(self):
        if not (self.ready_to_run() and self.has_run):
            return
        self.b_cross.setEnabled(False)
        self.b_cross.setText("Checking …")
        self.msg("Running all three models (the first time loads them, so it takes a few seconds) …")
        self.request_crosscheck.emit(self.composite().copy(), self.conf_s.value())

    def on_crosscheck(self, counts):
        self.cross = counts
        if self.last_run:
            row = dict(self.last_run, kind="crosscheck", time=time.strftime("%Y-%m-%d %H:%M:%S"),
                       crosscheck=" ".join(f"{k}={v}" for k, v in counts.items()))
            self.write_log(row)
        self.b_cross.setText("Cross-check models")
        self.b_cross.setEnabled(True)
        self.msg("Cross-check: " + "   ".join(f"{k}: {v}" for k, v in counts.items()))
        self.update_report()

    def update_report(self, stale=False):
        if self.base is None or self.loaded_model is None:
            self.report.setText("<span style='color:#8a8a8a'>Complete steps 1–3 to produce an assessment.</span>")
            return
        name = os.path.basename(self.path or "")
        t = self.truth.get(name)
        c = self.cases.get(name) if self.prev_pass else None
        site = c["title"] if c else (t["site"] + " airfield (synthetic)") if t else os.path.splitext(name)[0]
        if not self.has_run or stale:
            note = "Image changed: run detection again." if stale else "Click <b>Run detection</b>."
            self.report.setText(f"<b>Site:</b> {site}<br><b>Model:</b> {self.model_short()}<br><br>"
                                f"<span style='color:#8a8a8a'>{note}</span>")
            return
        planes = [d for d in self.dets if d.label == "plane"]
        others = len(self.dets) - len(planes)
        conf = confidence_word([d.score for d in planes])
        cc = {"HIGH": "#7bd36a", "MEDIUM": "#ffd600", "LOW": "#ff8c5a", "—": "#aaa"}[conf]
        lines = [f"<b>Site:</b> {site}", f"<b>Model:</b> {self.model_short()}",
                 f"<span style='font-size:15pt;font-weight:bold;color:#ffd600'>{len(planes)} aircraft</span>"
                 f"&nbsp;&nbsp;<span style='color:{cc};font-weight:bold'>confidence {conf}</span>"]
        if others:
            lines.append(f"Other objects: {others}")
        ref = [d for d in self.orig_dets_now() if d.label == "plane"]
        if self.prev_pass and self.orig_all is not None:
            delta = len(planes) - len(ref)
            col = "#ff6b6b" if (self.missing or self.new or delta) else "#9a9a9a"
            lines.append(f"<span style='color:{col}'>Previous pass: {len(ref)} aircraft "
                         f"({delta:+d}; {sum(d.label == 'plane' for d in self.missing)} gone, "
                         f"{sum(d.label == 'plane' for d in self.new)} new)</span>")
        elif self.modified and self.orig_all is not None:
            delta = len(planes) - len(ref)
            col = "#ff6b6b" if delta else "#9a9a9a"
            lines.append(f"<span style='color:{col}'>Original image: {len(ref)} aircraft found "
                         f"({delta:+d} after edits; {len(self.missing)} missing, {len(self.new)} new)</span>")
        if t:
            lines.append(f"<span style='color:#9a9a9a'>Ground truth (original image): {t['aircraft']} aircraft</span>")
        if self.cross:
            parts = []
            for k, v in self.cross.items():
                style = "font-weight:bold;color:#fff" if k == self.model_short() else "color:#cfcfcf"
                parts.append(f"<span style='{style}'>{k}: {v}</span>")
            hi, lo = max(self.cross.values()), min(self.cross.values())
            if hi - lo >= 4 and hi >= 2 * max(lo, 1):  # one model sees more than double another
                warn = "<br><span style='color:#ff6b6b'>⚠ models contradict each other</span>"
            else:
                warn = "<br><span style='color:#9a9a9a'>models broadly agree (agreement is not proof)</span>"
            lines.append("Cross-check: " + " · ".join(parts) + warn)
        if self.last_run:
            lines.append(f"<span style='color:#8a8a8a'>Run ID <b style='color:#cfcfcf'>{self.last_run['run_id']}</b>"
                         f" · threshold {self.last_run['threshold']}"
                         f"{' · edited image' if self.last_run['edited'] == 'yes' else ''}</span>")
        self.report.setText("<br>".join(lines))

    def on_det_failed(self, text):
        self.det_busy = False
        self.b_run.setText("Run detection")
        self.b_cross.setText("Cross-check models")
        self.update_flow()
        self.msg(text)
        QMessageBox.warning(self, "Detector", text)

    def show_help(self):
        QMessageBox.information(self, "Perception Lab: help", (
            "WORKFLOW\n"
            "1  Choose a model in the Detection panel and click Load model\n"
            "2  Double-click an image in the Images list\n"
            "3  Click Run detection (D). Tick 'Re-run after each edit' for live results\n\n"
            "EDITING\n"
            "R Select · M Move · H Pan · Space+drag or middle mouse to pan · Wheel to zoom\n"
            "Ctrl+C copy · Ctrl+V paste, then drag · Enter anchor/apply · Esc cancel\n"
            "Delete erase selection · Ctrl+Z / Ctrl+Y undo/redo · Ctrl+S save\n"
            "Sliders act on the pasted piece, else the selection, else the whole image.\n\n"
            "ANALYSIS\n"
            "B boxes · V AI-vision heat map · hold O (or the button) to see the original\n"
            "Cross-check models runs all three detectors on the current image."))

    def closeEvent(self, e):
        if not self.confirm_discard():
            e.ignore()
            return
        self.thread.quit()
        self.thread.wait(3000)
        e.accept()


STYLE = """
* { font-size: 9pt; }
QMainWindow, QWidget { background: #3b3b3b; color: #dcdcdc; }
QDockWidget::title { background: #303030; padding: 4px 6px; }
QMenuBar { background: #303030; }
QMenuBar::item:selected, QMenu::item:selected { background: #5a5a5a; }
QMenu { background: #333; border: 1px solid #222; }
QLabel#section { color: #9a9a9a; font-size: 8pt; font-weight: bold; padding-top: 4px; }
QLabel#step { color: #e8e8e8; font-size: 9pt; font-weight: bold; padding-top: 6px; }
QLabel#hint { color: #a8a8a8; }
QLabel#report { background: #2b2b2b; border: 1px solid #222; border-left: 3px solid #ffd600; padding: 6px; }
QFrame#rule { color: #2a2a2a; background: #2a2a2a; max-height: 1px; border: none; }
QPushButton, QToolButton { background: #4a4a4a; border: 1px solid #2c2c2c; padding: 4px 8px; border-radius: 2px; }
QPushButton:hover, QToolButton:hover { background: #565656; }
QPushButton:pressed, QToolButton:checked { background: #2e2e2e; border-color: #777; }
QPushButton#primary { background: #4d5f73; }
QPushButton#primary:hover { background: #5a6f86; }
QPushButton#run { background: #5b6e3a; font-weight: bold; padding: 7px; }
QPushButton#run:hover { background: #6a8044; }
QPushButton:disabled { color: #777; background: #424242; }
QComboBox { background: #4a4a4a; border: 1px solid #2c2c2c; padding: 3px 6px; }
QComboBox QAbstractItemView { background: #333; selection-background-color: #5a5a5a; }
QSlider::groove:horizontal { height: 4px; background: #262626; }
QSlider::sub-page:horizontal { background: #7a7a7a; }
QSlider::handle:horizontal { background: #cfcfcf; width: 10px; margin: -5px 0; border-radius: 2px; }
QSlider::handle:horizontal:disabled { background: #666; }
QListWidget { background: #2f2f2f; border: 1px solid #262626; }
QListWidget::item:selected { background: #4f5d6e; }
QTabWidget::pane { border: 1px solid #262626; }
QTabBar::tab { background: #333; padding: 4px 10px; border: 1px solid #262626; }
QTabBar::tab:selected { background: #464646; }
QStatusBar { background: #303030; }
QStatusBar QLabel { color: #bdbdbd; padding: 0 6px; }
QCheckBox::indicator { width: 12px; height: 12px; }
QToolTip { background: #222; color: #ddd; border: 1px solid #555; }
QScrollArea { background: transparent; }
"""


def main():
    QApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE)
    w = Editor()
    w.show()
    if len(sys.argv) > 1 and os.path.exists(sys.argv[1]):
        w.open_path(sys.argv[1])
    sys.exit(app.exec())


if __name__ == "__main__":
    try:
        main()
    except Exception:
        with open(os.path.join(ROOT, "error_log.txt"), "w") as f:
            traceback.print_exc(file=f)
        raise
