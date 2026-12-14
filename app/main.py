"""Perception Lab: a minimal image editor with a built-in YOLO11s-OBB detector.

Edit overhead imagery (blur, fog, noise, erase, copy and paste, adversarial patches)
and see straight away what the detector still finds.
"""
from __future__ import annotations

import math
import os
import sys
import time
import traceback

import numpy as np
from PIL import Image
from PySide6.QtCore import QObject, QPointF, QRectF, QSize, Qt, QThread, QTimer, Signal
from PySide6.QtGui import (QAction, QActionGroup, QColor, QFont, QIcon, QImage, QKeySequence, QPainter,
                           QPalette, QPen, QPixmap, QPolygonF)
from PySide6.QtWidgets import (QApplication, QButtonGroup, QCheckBox, QDockWidget, QFileDialog, QFrame,
                               QGridLayout, QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QMainWindow,
                               QMessageBox, QPushButton, QSlider, QTabWidget, QToolButton, QVBoxLayout, QWidget)

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

import imageops  # noqa: E402
from detector import CLASSES, Detector  # noqa: E402

DATASET_DIR = os.path.join(ROOT, "dataset")
PATCH_DIR = os.path.join(ROOT, "adversarial", "patches")
SAVE_DIR = os.path.join(ROOT, "my_edits")
IMAGE_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")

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


# --------------------------------------------------------------------------- detection worker
class DetectWorker(QObject):
    ready = Signal(str)
    done = Signal(int, list, float)
    failed = Signal(str)

    def __init__(self):
        super().__init__()
        self.det = None

    def load(self):
        try:
            self.det = Detector()
            self.ready.emit("Detector ready (YOLO11s-OBB, CPU)")
        except Exception as e:  # pragma: no cover - shown to user
            self.failed.emit(f"Could not load detector: {e}")

    def run(self, rev: int, img: np.ndarray, conf: float):
        if self.det is None:
            self.load()
            if self.det is None:
                return
        try:
            t = time.time()
            dets = self.det(img, conf=conf)
            self.done.emit(rev, dets, time.time() - t)
        except Exception as e:  # pragma: no cover
            self.failed.emit(f"Detection failed: {e}")


# --------------------------------------------------------------------------- canvas
class Canvas(QWidget):
    """Draws the image, the selection, the floating paste and detection boxes."""
    cursorInfo = Signal(str)
    selectionChanged = Signal()
    floatMoved = Signal()
    liftRequested = Signal()

    def __init__(self, editor):
        super().__init__()
        self.ed = editor
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMinimumSize(400, 300)
        self.qimg: QImage | None = None
        self.zoom = 1.0
        self.origin = QPointF(0, 0)
        self.tool = "select"
        self._drag = None  # (kind, start_widget_pos, extra)
        self._space = False
        self.ants = 0
        t = QTimer(self)
        t.timeout.connect(self._tick)
        t.start(150)

    def _tick(self):
        if self.ed.sel is not None or self.ed.floating is not None:
            self.ants = (self.ants + 1) % 8
            self.update()

    # coordinates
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
        self.zoom = min((self.width() - 20) / w, (self.height() - 20) / h)
        self.zoom = max(0.05, self.zoom)
        self.origin = QPointF((self.width() - w * self.zoom) / 2, (self.height() - h * self.zoom) / 2)
        self.update()

    def set_zoom(self, z: float, anchor: QPointF | None = None):
        z = max(0.05, min(16.0, z))
        if anchor is None:
            anchor = QPointF(self.width() / 2, self.height() / 2)
        ip = self.to_img(anchor)
        self.zoom = z
        self.origin = QPointF(anchor.x() - ip.x() * z, anchor.y() - ip.y() * z)
        self.update()
        self.ed.update_status_zoom()

    # painting
    def paintEvent(self, _):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(40, 40, 40))
        if self.qimg is None:
            p.setPen(QColor(150, 150, 150))
            p.drawText(self.rect(), Qt.AlignCenter, "File > Open, or double-click an image in the Images list")
            return
        w, h = self.qimg.width(), self.qimg.height()
        target = QRectF(self.origin.x(), self.origin.y(), w * self.zoom, h * self.zoom)
        p.setRenderHint(QPainter.SmoothPixmapTransform, self.zoom < 2)
        p.drawImage(target, self.qimg)

        if self.ed.show_boxes and (self.ed.dets or self.ed.missing):
            p.setRenderHint(QPainter.Antialiasing, True)
            f = QFont(self.font())
            f.setPointSize(8)
            f.setBold(True)
            p.setFont(f)
            items = [(d, False) for d in self.ed.missing] + [(d, True) for d in self.ed.dets]
            for d, present in items:
                col = CLASS_COLOURS.get(d.label, QColor(200, 200, 255)) if present else QColor(255, 60, 60)
                poly = QPolygonF([self.to_wid(x, y) for x, y in d.corners()])
                p.setPen(QPen(col, 2, Qt.SolidLine if present else Qt.DashLine))
                p.setBrush(Qt.NoBrush)
                p.drawPolygon(poly)
                top = min(poly, key=lambda q: q.y())
                if not present:
                    txt = f"MISSING {d.label}"
                else:
                    txt = ("NEW " if d in self.ed.new else "") + f"{d.label} {d.score:.2f}"
                tw = p.fontMetrics().horizontalAdvance(txt) + 6
                r = QRectF(top.x() - tw / 2, top.y() - 16, tw, 14)
                p.fillRect(r, QColor(0, 0, 0, 170))
                p.setPen(col)
                p.drawText(r, Qt.AlignCenter, txt)
            p.setRenderHint(QPainter.Antialiasing, False)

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
            a, b = self.to_wid(x0, y0), self.to_wid(x1, y1)
            ants_rect(QRectF(a, b))
        fl = self.ed.floating
        if fl is not None:
            x0, y0, x1, y1 = self.ed.floating_bounds()
            a, b = self.to_wid(x0, y0), self.to_wid(x1, y1)
            r = QRectF(a, b)
            ants_rect(r)
            p.setPen(QPen(QColor(255, 170, 0), 1))
            p.drawRect(r.adjusted(-2, -2, 2, 2))

    # interaction
    def wheelEvent(self, e):
        step = 1.15 if e.angleDelta().y() > 0 else 1 / 1.15
        self.set_zoom(self.zoom * step, e.position())

    def keyPressEvent(self, e):
        if e.key() == Qt.Key_Space and not e.isAutoRepeat():
            self._space = True
            self.setCursor(Qt.OpenHandCursor)
        else:
            super().keyPressEvent(e)

    def keyReleaseEvent(self, e):
        if e.key() == Qt.Key_Space and not e.isAutoRepeat():
            self._space = False
            self._apply_cursor()
        else:
            super().keyReleaseEvent(e)

    def _apply_cursor(self):
        self.setCursor({"select": Qt.CrossCursor, "move": Qt.SizeAllCursor, "pan": Qt.OpenHandCursor}[self.tool])

    def set_tool(self, tool):
        self.tool = tool
        self._apply_cursor()

    def _in_floating(self, ip: QPointF):
        if self.ed.floating is None:
            return False
        x0, y0, x1, y1 = self.ed.floating_bounds()
        return x0 <= ip.x() <= x1 and y0 <= ip.y() <= y1

    def _in_sel(self, ip: QPointF):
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
            self.liftRequested.emit()  # copy selection into a floating piece, then drag it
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
            d = pos - start
            self.origin = extra + d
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
            if s is not None and (s[2] - s[0] < 2 or s[3] - s[1] < 2):
                self.ed.set_selection(None)
            else:
                self.ed.set_selection(s)
        elif kind == "float":
            self.ed.changed()

    def resizeEvent(self, e):
        if self.qimg is not None and e.oldSize().width() > 0:
            # keep the image centred-ish when the window resizes
            dx = (e.size().width() - e.oldSize().width()) / 2
            dy = (e.size().height() - e.oldSize().height()) / 2
            self.origin += QPointF(dx, dy)
        super().resizeEvent(e)


# --------------------------------------------------------------------------- side panel helpers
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
        self.val.setMinimumWidth(44)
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
        self._label()

    def _label(self):
        v = self.value()
        self.val.setText(f"{v:.{self.dec}f}{self.suffix}")

    def _changed(self, _):
        self._label()
        self.valueChanged.emit(self.value())


def section(title):
    lab = QLabel(title.upper())
    lab.setObjectName("section")
    return lab


def hline():
    f = QFrame()
    f.setFrameShape(QFrame.HLine)
    f.setObjectName("rule")
    return f


# --------------------------------------------------------------------------- main window
class Editor(QMainWindow):
    request_detect = Signal(int, object, float)

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Perception Lab")
        self.resize(1500, 900)
        self.path = None
        self.base: np.ndarray | None = None
        self.sel = None  # (x0, y0, x1, y1) image coords, ints
        self.adj = imageops.defaults()
        self.floating = None  # dict(pixels, scale, angle, flip, cx, cy, rgba)
        self.clipboard: np.ndarray | None = None
        self.undo_stack, self.redo_stack = [], []
        self.modified = False
        self.dets = []
        self.missing, self.new = [], []
        self.orig_all = None
        self.show_boxes = True
        self.rev = 0
        self.det_busy = False
        self.det_pending = False
        self.seed = 0
        self._composite_cache = None

        self.canvas = Canvas(self)
        self.setCentralWidget(self.canvas)
        self.canvas.cursorInfo.connect(lambda s: self.st_pos.setText(s))
        self.canvas.floatMoved.connect(self.refresh)
        self.canvas.liftRequested.connect(self.lift_selection)

        self._build_menus()
        self._build_left()
        self._build_status()
        self._build_right()
        self._start_detector()
        self.canvas.set_tool("select")
        self.populate_lists()

        self.detect_timer = QTimer(self)
        self.detect_timer.setSingleShot(True)
        self.detect_timer.timeout.connect(self.run_detection)

    # ---------- UI construction
    def _build_menus(self):
        mb = self.menuBar()

        def act(menu, text, slot, key=None, checkable=False, checked=False):
            a = QAction(text, self)
            if key:
                a.setShortcut(QKeySequence(key))
            a.setCheckable(checkable)
            if checkable:
                a.setChecked(checked)
                a.toggled.connect(slot)
            else:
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
        act(m, "&Quit", self.close, "Ctrl+Q")

        m = mb.addMenu("&Edit")
        act(m, "&Undo", self.undo, QKeySequence.Undo)
        act(m, "&Redo", self.redo, "Ctrl+Y")
        m.addSeparator()
        act(m, "&Copy", self.copy, QKeySequence.Copy)
        act(m, "&Paste", self.paste, QKeySequence.Paste)
        act(m, "&Anchor Pasted Piece", self.anchor, "Return")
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
        self.act_boxes = act(m, "Show Detection &Boxes", self.set_show_boxes, "B", True, True)

        m = mb.addMenu("&Detect")
        act(m, "&Run Detection", self.run_detection, "D")
        self.act_live = act(m, "&Live Detection (after every edit)", self.set_live, None, True, True)

        m = mb.addMenu("&Help")
        act(m, "&Shortcuts", self.show_help, "F1")

        self.addAction(QAction(self, shortcut=QKeySequence("Escape"), triggered=self.escape))

    def _dock(self, title, widget, area):
        d = QDockWidget(title, self)
        d.setWidget(widget)
        d.setFeatures(QDockWidget.DockWidgetMovable | QDockWidget.DockWidgetFloatable)
        self.addDockWidget(area, d)
        return d

    def _build_left(self):
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(6, 6, 6, 6)
        v.setSpacing(6)
        v.addWidget(section("Tools"))
        row = QHBoxLayout()
        row.setSpacing(2)
        self.tool_group = QButtonGroup(self)
        self.tool_buttons = {}
        for key, text, tip in (("select", "Select", "Rectangle select (R)"), ("move", "Move", "Move pasted piece (M)"),
                               ("pan", "Pan", "Pan the view (H) - or hold Space / middle mouse")):
            b = QToolButton()
            b.setText(text)
            b.setToolTip(tip)
            b.setCheckable(True)
            b.setMinimumWidth(58)
            b.clicked.connect(lambda _=False, k=key: self.set_tool(k))
            self.tool_group.addButton(b)
            self.tool_buttons[key] = b
            row.addWidget(b)
        row.addStretch()
        v.addLayout(row)
        for k, key in (("select", "R"), ("move", "M"), ("pan", "H")):
            self.addAction(QAction(self, shortcut=QKeySequence(key), triggered=lambda _=False, t=k: self.set_tool(t)))
        self.tool_buttons["select"].setChecked(True)

        v.addWidget(hline())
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
        self.tabs.addTab(self.img_list, "Images")
        self.tabs.addTab(self.patch_list, "Patches")
        v.addWidget(self.tabs, 1)
        w.setMinimumWidth(230)
        self._dock("Toolbox", w, Qt.LeftDockWidgetArea)

    def _build_right(self):
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(8, 6, 8, 6)
        v.setSpacing(5)

        v.addWidget(section("Adjust"))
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
        b_apply = QPushButton("Apply")
        b_apply.setToolTip("Bake the adjustments into the image (Enter)")
        b_apply.clicked.connect(self.anchor)
        b_reset = QPushButton("Reset")
        b_reset.setToolTip("Put all sliders back to zero")
        b_reset.clicked.connect(self.reset_sliders)
        r.addWidget(b_apply)
        r.addWidget(b_reset)
        v.addLayout(r)

        v.addWidget(hline())
        v.addWidget(section("Selection"))
        g = QGridLayout()
        g.setSpacing(3)
        for i, (text, slot, tip) in enumerate((
                ("Copy", self.copy, "Ctrl+C"), ("Paste", self.paste, "Ctrl+V - then drag the piece"),
                ("Erase", self.erase, "Delete - fill the selection from its surroundings"),
                ("Select none", self.select_none, "Ctrl+Shift+A"))):
            b = QPushButton(text)
            b.setToolTip(tip)
            b.clicked.connect(slot)
            g.addWidget(b, i // 2, i % 2)
        v.addLayout(g)

        v.addWidget(hline())
        v.addWidget(section("Pasted piece"))
        self.scale_s = LabeledSlider("Scale", 0.1, 4.0, 1.0, 2, "x")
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

        v.addWidget(hline())
        v.addWidget(section("Detector"))
        self.conf_s = LabeledSlider("Confidence threshold", 0.05, 0.95, 0.25)
        self.conf_s.valueChanged.connect(lambda _: self.schedule_detect(150))
        v.addWidget(self.conf_s)
        r = QHBoxLayout()
        b = QPushButton("Detect")
        b.setObjectName("primary")
        b.setToolTip("Run YOLO11s-OBB on the image as it looks now (D)")
        b.clicked.connect(self.run_detection)
        r.addWidget(b)
        self.live_cb = QCheckBox("Live")
        self.live_cb.setChecked(True)
        self.live_cb.setToolTip("Re-run detection after every edit")
        self.live_cb.toggled.connect(self.set_live)
        r.addWidget(self.live_cb)
        self.box_cb = QCheckBox("Boxes")
        self.box_cb.setChecked(True)
        self.box_cb.toggled.connect(self.set_show_boxes)
        r.addWidget(self.box_cb)
        v.addLayout(r)
        self.det_summary = QLabel("—")
        self.det_summary.setObjectName("big")
        v.addWidget(self.det_summary)
        self.change_lbl = QLabel("Changes vs original: —")
        self.change_lbl.setToolTip("Red dashed boxes: found in the original, missing now. 'NEW': not in the original.")
        v.addWidget(self.change_lbl)
        self.det_list = QListWidget()
        self.det_list.setMinimumHeight(110)
        v.addWidget(self.det_list, 1)
        w.setMinimumWidth(250)
        self._dock("Tool Options", w, Qt.RightDockWidgetArea)
        self.update_panels()

    def _build_status(self):
        sb = self.statusBar()
        self.st_msg = QLabel("")
        self.st_pos = QLabel("")
        self.st_sel = QLabel("")
        self.st_zoom = QLabel("")
        sb.addWidget(self.st_msg, 1)
        for lab in (self.st_pos, self.st_sel, self.st_zoom):
            lab.setMinimumWidth(120)
            sb.addPermanentWidget(lab)

    def _start_detector(self):
        self.det_thread = QThread(self)
        self.worker = DetectWorker()
        self.worker.moveToThread(self.det_thread)
        self.worker.ready.connect(self.msg)
        self.worker.failed.connect(self.on_det_failed)
        self.worker.done.connect(self.on_det_done)
        self.request_detect.connect(self.worker.run)
        self.det_thread.started.connect(self.worker.load)
        self.det_thread.start()
        self.msg("Loading detector ...")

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
            for f in sorted(os.listdir(PATCH_DIR)):
                if f.lower().endswith(IMAGE_EXT):
                    p = os.path.join(PATCH_DIR, f)
                    it = QListWidgetItem(os.path.splitext(f)[0].replace("_", " "))
                    it.setData(Qt.UserRole, p)
                    it.setIcon(self._thumb(p, 40, 40))
                    self.patch_list.addItem(it)

    @staticmethod
    def _thumb(path, w, h):
        try:
            im = Image.open(path).convert("RGB")
            im.thumbnail((w * 2, h * 2))
            return QIcon(QPixmap.fromImage(to_qimage(np.asarray(im))))
        except Exception:
            return QIcon()

    # ---------- state helpers
    def msg(self, text):
        self.st_msg.setText(text)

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
            return f"{x}, {y}   RGB {r} {g} {b}"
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

    # ---------- compositing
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
        """Something visible changed: redraw, mark dirty, re-detect if live."""
        self.modified = True
        self.refresh()
        if self.live_cb.isChecked():
            self.schedule_detect(250)
        else:
            self.dets, self.missing, self.new = [], [], []
            self.det_summary.setText("— (press Detect)")

    def push_undo(self):
        self.undo_stack.append(self.base.copy())
        del self.undo_stack[:-25]
        self.redo_stack.clear()

    def pending(self):
        return self.floating is not None or not imageops.is_identity(self.adj)

    def commit(self):
        """Bake slider adjustments and any floating piece into the base image."""
        if self.base is None or not self.pending():
            return
        img = self.composite()
        self.push_undo()
        self.base = img.copy()
        self.floating = None
        self.adj = imageops.defaults()
        for k, s in self.sliders.items():
            s.setValue(self.adj[k])
        self.seed += 1
        self.scale_s.setValue(1.0)
        self.rot_s.setValue(0)
        self._composite_cache = None

    # ---------- file operations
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
        self.sel = None
        self.floating = None
        self.reset_sliders(redraw=False)
        self.undo_stack.clear()
        self.redo_stack.clear()
        self.modified = False
        self.dets = []
        self.det_list.clear()
        self.setWindowTitle(f"Perception Lab — {os.path.basename(p)}  ({img.shape[1]}×{img.shape[0]})")
        self.refresh(refit=True)
        self.msg(f"Opened {os.path.basename(p)}")
        self.orig_all = None
        self.missing, self.new = [], []
        self.request_detect.emit(-1, img.copy(), 0.05)  # reference for change detection
        self.schedule_detect(0)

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

    # ---------- edit operations
    def undo(self):
        if not self.undo_stack:
            if self.pending():
                self.cancel_pending()
            return
        if self.pending():
            self.cancel_pending()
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
        if not live and rect != self.sel:
            # a new selection starts a fresh set of adjustments
            if self.floating is None and not imageops.is_identity(self.adj):
                self.commit()
        self.sel = rect
        self._composite_cache = None
        if not live:
            self.refresh()
        else:
            self.update_panels()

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
        self.msg(f"Copied {w} × {h} px — press Ctrl+V to paste, then drag it")

    def _system_clipboard_pixels(self):
        qi = QApplication.clipboard().image()
        if qi.isNull():
            return None
        qi = qi.convertToFormat(QImage.Format_RGB888)
        ptr = qi.constBits()
        arr = np.frombuffer(ptr, np.uint8, qi.sizeInBytes()).reshape(qi.height(), qi.bytesPerLine())
        return arr[:, :qi.width() * 3].reshape(qi.height(), qi.width(), 3).copy()

    def paste(self):
        px = self.clipboard
        if px is None:
            px = self._system_clipboard_pixels()
        if px is None:
            self.msg("Nothing to paste — select an area and press Copy first")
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
        self.msg(f"Pasted {os.path.basename(p)} — drag it into place, Enter to anchor")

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
        self.msg("Copy lifted — drag it, Enter to anchor")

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

    # ---------- detection
    def set_live(self, on):
        self.live_cb.blockSignals(True)
        self.live_cb.setChecked(on)
        self.live_cb.blockSignals(False)
        self.act_live.blockSignals(True)
        self.act_live.setChecked(on)
        self.act_live.blockSignals(False)
        if on:
            self.schedule_detect(0)

    def set_show_boxes(self, on):
        self.show_boxes = on
        for w in (self.box_cb, self.act_boxes):
            w.blockSignals(True)
            w.setChecked(on)
            w.blockSignals(False)
        self.canvas.update()

    def schedule_detect(self, ms):
        if self.base is not None and (self.live_cb.isChecked() or ms == 0):
            self.detect_timer.start(ms)

    def run_detection(self):
        if self.base is None:
            return
        if self.det_busy:
            self.det_pending = True
            return
        self.det_busy = True
        self.rev += 1
        self.msg("Detecting ...")
        self.request_detect.emit(self.rev, self.composite().copy(), self.conf_s.value())

    def on_det_done(self, rev, dets, secs):
        if rev == -1:  # detections on the untouched original
            self.orig_all = dets
            return
        self.det_busy = False
        if self.det_pending:
            self.det_pending = False
            self.run_detection()
            return
        self.dets = dets
        counts = {}
        for d in dets:
            counts[d.label] = counts.get(d.label, 0) + 1
        planes = counts.get("plane", 0)
        others = sum(v for k, v in counts.items() if k != "plane")
        self.det_summary.setText(f"{planes} plane{'s' if planes != 1 else ''}" +
                                 (f"  ·  {others} other" if others else ""))
        self.compare_with_original()
        self.det_list.clear()
        for d in self.missing:
            self.det_list.addItem(f"MISSING  {d.label:<14} was {d.score:.2f}")
        for d in dets:
            tag = "NEW  " if d in self.new else ""
            self.det_list.addItem(f"{tag}{d.label:<14} {d.score:.2f}   @ {d.cx:.0f}, {d.cy:.0f}")
        self.msg(f"Detection: {len(dets)} objects in {secs:.2f}s")
        self.canvas.update()

    def compare_with_original(self):
        """Change detection: which objects vanished or appeared compared with the original image."""
        self.missing, self.new = [], []
        if self.orig_all is None or not self.modified:
            self.change_lbl.setText("Changes vs original: —" if self.orig_all is None else
                                    "Changes vs original: none (unedited)")
            return
        conf = self.conf_s.value()
        ref = [d for d in self.orig_all if d.score >= conf]

        def match(a, pool):
            r = 0.5 * max(a.w, a.h)
            return any(b.label == a.label and (a.cx - b.cx) ** 2 + (a.cy - b.cy) ** 2 < r * r for b in pool)

        # an object only counts as missing if even a weak detection is gone
        self.missing = [d for d in ref if not match(d, self.dets)]
        self.new = [d for d in self.dets if not match(d, self.orig_all)]
        self.change_lbl.setText(f"Changes vs original:  {len(self.missing)} missing  ·  {len(self.new)} new")

    def on_det_failed(self, text):
        self.det_busy = False
        self.msg(text)
        QMessageBox.warning(self, "Detector", text)

    def show_help(self):
        QMessageBox.information(self, "Shortcuts", (
            "R  Select tool   ·   M  Move tool   ·   H  Pan tool\n"
            "Space + drag or middle mouse  Pan   ·   Wheel  Zoom\n"
            "Ctrl+0  Fit   ·   Ctrl+1  100%\n\n"
            "Ctrl+C  Copy selection   ·   Ctrl+V  Paste (then drag)\n"
            "Enter  Anchor paste / apply sliders   ·   Esc  Cancel paste / deselect\n"
            "Delete  Erase selection (fill from edges)\n"
            "Ctrl+Z / Ctrl+Y  Undo / Redo   ·   Ctrl+S  Save As\n\n"
            "D  Run detection   ·   B  Show/hide boxes\n\n"
            "Sliders act on the pasted piece if there is one, otherwise on the\n"
            "selection, otherwise on the whole image. Detection always runs on\n"
            "the image exactly as you see it."))

    def closeEvent(self, e):
        if not self.confirm_discard():
            e.ignore()
            return
        self.det_thread.quit()
        self.det_thread.wait(3000)
        e.accept()


STYLE = """
* { font-size: 9pt; }
QMainWindow, QWidget { background: #3b3b3b; color: #dcdcdc; }
QDockWidget::title { background: #303030; padding: 4px 6px; }
QMenuBar { background: #303030; }
QMenuBar::item:selected, QMenu::item:selected { background: #5a5a5a; }
QMenu { background: #333; border: 1px solid #222; }
QLabel#section { color: #9a9a9a; font-size: 8pt; font-weight: bold; padding-top: 4px; }
QLabel#hint { color: #a8a8a8; font-style: italic; }
QLabel#big { font-size: 13pt; font-weight: bold; color: #ffd600; padding: 2px 0; }
QFrame#rule { color: #2a2a2a; background: #2a2a2a; max-height: 1px; border: none; }
QPushButton, QToolButton { background: #4a4a4a; border: 1px solid #2c2c2c; padding: 4px 8px; border-radius: 2px; }
QPushButton:hover, QToolButton:hover { background: #565656; }
QPushButton:pressed, QToolButton:checked { background: #2e2e2e; border-color: #777; }
QPushButton#primary { background: #5b6e3a; }
QPushButton#primary:hover { background: #6a8044; }
QPushButton:disabled { color: #777; background: #424242; }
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
        log = os.path.join(ROOT, "error_log.txt")
        with open(log, "w") as f:
            traceback.print_exc(file=f)
        raise
