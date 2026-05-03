#!/usr/bin/env python3
"""
OBD Scope — Live ELM327 PID graphing tool
Linux · PyQtGraph · ELM327 USB
"""

import sys, time, json, threading, collections, os, argparse

import obd
from obd import OBDCommand
from obd.protocols import ECU
import obd.decoders as decoders

from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QComboBox, QLineEdit, QDialog, QDialogButtonBox,
    QFormLayout, QColorDialog, QMessageBox, QFrame, QScrollArea,
    QToolButton, QSplitter, QGroupBox, QTabWidget, QStackedWidget,
    QListWidget, QSizePolicy,
)
from PyQt6.QtCore import Qt, QTimer, pyqtSignal, QObject
from PyQt6.QtGui import QColor, QPalette

import pyqtgraph as pg
import numpy as np

# ── Palette ──────────────────────────────────────────────────────────────────
P = {
    "bg":       "#0d0f14",
    "panel":    "#13161e",
    "panel2":   "#181c26",
    "border":   "#1e2230",
    "accent":   "#00e5ff",
    "accent2":  "#ff4757",
    "text":     "#c8cdd8",
    "dim":      "#555e72",
    "green":    "#39ff84",
    "yellow":   "#f7c948",
}

TRACE_COLORS = [
    "#00e5ff","#39ff84","#ff4757","#f7c948",
    "#b388ff","#ff6e40","#18ffff","#ea80fc",
]

HISTORY_LEN = 600   # samples per channel

# ── Standard PIDs ────────────────────────────────────────────────────────────
STANDARD_PIDS = [
    ("RPM",               obd.commands.RPM),
    ("Speed (km/h)",      obd.commands.SPEED),
    ("Coolant Temp",      obd.commands.COOLANT_TEMP),
    ("Intake Air Temp",   obd.commands.INTAKE_TEMP),
    ("Throttle Pos",      obd.commands.THROTTLE_POS),
    ("Engine Load",       obd.commands.ENGINE_LOAD),
    ("MAF",               obd.commands.MAF),
    ("Short Fuel Trim 1", obd.commands.SHORT_FUEL_TRIM_1),
    ("Long Fuel Trim 1",  obd.commands.LONG_FUEL_TRIM_1),
    ("O2 B1S1 Voltage",   obd.commands.O2_B1S1),
    ("O2 B1S2 Voltage",   obd.commands.O2_B1S2),
    ("Fuel Pressure",     obd.commands.FUEL_PRESSURE),
    ("Barometric Press",  obd.commands.BAROMETRIC_PRESSURE),
    ("Timing Advance",    obd.commands.TIMING_ADVANCE),
    ("Run Time",          obd.commands.RUN_TIME),
]

CUSTOM_PIDS_FILE = os.path.expanduser("~/.config/obd_scope_custom_pids.json")


def load_custom_pids():
    if os.path.exists(CUSTOM_PIDS_FILE):
        try:
            with open(CUSTOM_PIDS_FILE) as f:
                return json.load(f)
        except Exception:
            pass
    return []


def save_custom_pids(pids):
    os.makedirs(os.path.dirname(CUSTOM_PIDS_FILE), exist_ok=True)
    with open(CUSTOM_PIDS_FILE, "w") as f:
        json.dump(pids, f, indent=2)


def make_custom_command(name, pid_hex):
    pid_int = int(pid_hex, 16)
    return OBDCommand(
        name, f"Custom: {name}",
        b"01" + f"{pid_int:02X}".encode(),
        0, decoders.raw_string, ECU.ENGINE, True,
    )


# ── OBD worker ───────────────────────────────────────────────────────────────
class OBDWorker(QObject):
    data_ready     = pyqtSignal(str, float)
    status_changed = pyqtSignal(str, bool)

    def __init__(self):
        super().__init__()
        self._conn = None
        self._channels: dict[str, object] = {}
        self._lock = threading.Lock()
        self._running = False

    def connect(self, port):
        self.status_changed.emit("Connecting…", False)
        try:
            self._conn = obd.OBD(portstr=port, fast=False, timeout=1)
            if self._conn.is_connected():
                self.status_changed.emit(f"Connected · {port}", True)
                self._start_loop()
            else:
                self.status_changed.emit("Connection failed", False)
                self._conn = None
        except Exception as e:
            self.status_changed.emit(f"Error: {e}", False)
            self._conn = None

    def connect_demo(self):
        self._conn = None
        self.status_changed.emit("Demo mode", True)
        self._start_loop()

    def disconnect(self):
        self._running = False
        if self._conn:
            self._conn.close()
            self._conn = None
        self.status_changed.emit("Disconnected", False)

    def add_channel(self, key, cmd):
        with self._lock:
            self._channels[key] = cmd

    def remove_channel(self, key):
        with self._lock:
            self._channels.pop(key, None)

    def _start_loop(self):
        self._running = True
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        demo_t = 0.0
        while self._running:
            with self._lock:
                ch = dict(self._channels)
            for key, cmd in ch.items():
                v = self._query(cmd, demo_t)
                if v is not None:
                    self.data_ready.emit(key, v)
            demo_t += 0.1
            time.sleep(0.05)

    def _query(self, cmd, t):
        if self._conn is None:
            n = cmd.name if hasattr(cmd, "name") else str(cmd)
            if "RPM"      in n: return 800 + 600*abs(np.sin(t*0.3))  + np.random.normal(0,10)
            if "SPEED"    in n or "Speed"    in n: return 60 + 20*np.sin(t*0.1)
            if "TEMP"     in n or "Temp"     in n: return 85 + 5*np.sin(t*0.05)
            if "THROTTLE" in n or "Throttle" in n: return 15 + 10*abs(np.sin(t*0.4))
            if "LOAD"     in n or "Load"     in n: return 30 + 20*abs(np.sin(t*0.25))
            if "MAF"      in n: return 5 + 3*abs(np.sin(t*0.3))
            if "FUEL"     in n or "Trim"     in n: return np.random.normal(0,2)
            if "O2"       in n: return 0.45 + 0.4*np.sin(t*2)
            return 50 + 20*np.sin(t*0.2) + np.random.normal(0,1)
        try:
            r = self._conn.query(cmd)
            if r.is_null(): return None
            v = r.value
            return float(v.magnitude) if hasattr(v, "magnitude") else float(v)
        except Exception:
            return None


# ── Add-channel dialog ───────────────────────────────────────────────────────
class AddChannelDialog(QDialog):
    def __init__(self, custom_pids, existing_keys, color_hint, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Add Channel")
        self.setModal(True)
        self.setMinimumWidth(400)
        self._selected_color = color_hint
        self._custom_pids = custom_pids

        layout = QVBoxLayout(self)
        layout.setSpacing(10)

        tab_row = QHBoxLayout()
        self._btn_std = QPushButton("Standard PIDs")
        self._btn_cus = QPushButton("Custom PIDs")
        self._btn_new = QPushButton("+ New Custom")
        for b in (self._btn_std, self._btn_cus, self._btn_new):
            b.setCheckable(True)
            b.setFixedHeight(28)
            tab_row.addWidget(b)
        layout.addLayout(tab_row)
        self._btn_std.setChecked(True)
        self._btn_std.clicked.connect(lambda: self._switch(0))
        self._btn_cus.clicked.connect(lambda: self._switch(1))
        self._btn_new.clicked.connect(lambda: self._switch(2))

        self._std_list = QListWidget()
        for label, _ in STANDARD_PIDS:
            if label not in existing_keys:
                self._std_list.addItem(label)
        layout.addWidget(self._std_list)

        self._cus_list = QListWidget()
        self._refresh_custom()
        layout.addWidget(self._cus_list)
        self._cus_list.hide()

        self._new_form = QWidget()
        fl = QFormLayout(self._new_form)
        self._new_name = QLineEdit(); self._new_name.setPlaceholderText("e.g. Boost Pressure")
        self._new_pid  = QLineEdit(); self._new_pid.setPlaceholderText("hex PID e.g. 0B")
        self._new_unit = QLineEdit(); self._new_unit.setPlaceholderText("e.g. kPa  (optional)")
        fl.addRow("Name", self._new_name)
        fl.addRow("PID",  self._new_pid)
        fl.addRow("Unit", self._new_unit)
        layout.addWidget(self._new_form)
        self._new_form.hide()

        cr = QHBoxLayout()
        cr.addWidget(QLabel("Trace colour:"))
        self._color_btn = QPushButton()
        self._color_btn.setFixedSize(60, 24)
        self._update_color_btn()
        self._color_btn.clicked.connect(self._pick_color)
        cr.addWidget(self._color_btn); cr.addStretch()
        layout.addLayout(cr)

        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok |
                              QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        layout.addWidget(bb)

    def _switch(self, idx):
        self._btn_std.setChecked(idx==0)
        self._btn_cus.setChecked(idx==1)
        self._btn_new.setChecked(idx==2)
        self._std_list.setVisible(idx==0)
        self._cus_list.setVisible(idx==1)
        self._new_form.setVisible(idx==2)

    def _refresh_custom(self):
        self._cus_list.clear()
        for p in self._custom_pids:
            self._cus_list.addItem(f"{p['name']}  (0x{p['pid']})")

    def _pick_color(self):
        c = QColorDialog.getColor(QColor(self._selected_color), self)
        if c.isValid():
            self._selected_color = c.name()
            self._update_color_btn()

    def _update_color_btn(self):
        self._color_btn.setStyleSheet(
            f"background:{self._selected_color};border-radius:4px;border:1px solid #333;")

    def get_result(self):
        color = self._selected_color
        if self._btn_new.isChecked():
            name = self._new_name.text().strip()
            pid  = self._new_pid.text().strip().upper().lstrip("0x").lstrip("0X")
            unit = self._new_unit.text().strip()
            if not name or not pid: return None
            entry = {"name": name, "pid": pid, "unit": unit}
            if not any(p["pid"]==pid for p in self._custom_pids):
                self._custom_pids.append(entry)
                save_custom_pids(self._custom_pids)
            return (f"custom_{pid}", name, make_custom_command(name, pid), color, unit)
        if self._btn_cus.isChecked():
            row = self._cus_list.currentRow()
            if row < 0: return None
            p = self._custom_pids[row]
            return (f"custom_{p['pid']}", p["name"],
                    make_custom_command(p["name"], p["pid"]), color, p.get("unit",""))
        sel = self._std_list.selectedItems()
        if not sel: return None
        label = sel[0].text()
        for lbl, cmd in STANDARD_PIDS:
            if lbl == label:
                return (label, label, cmd, color, "")
        return None


# ── Channel strip ─────────────────────────────────────────────────────────────
class ChannelStrip(QFrame):
    remove_requested = pyqtSignal(str)
    hide_requested   = pyqtSignal(str)
    show_requested   = pyqtSignal(str)
    clicked          = pyqtSignal(str)

    def __init__(self, key, label, color, unit, parent=None):
        super().__init__(parent)
        self.key   = key
        self.unit  = unit
        self.color = color
        self._vis  = True
        self.setFixedHeight(46)
        self._style_on  = (
            f"QFrame#strip{{background:{P['panel2']};border-radius:6px;"
            f"border-left:3px solid {color};margin-bottom:2px;}}"
            f"QFrame#strip:hover{{background:{P['panel']};}}"
        )
        self._style_off = (
            f"QFrame#strip{{background:{P['bg']};border-radius:6px;"
            f"border-left:3px solid {P['border']};margin-bottom:2px;}}"
        )
        self.setObjectName("strip")
        self.setStyleSheet(self._style_on)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

        row = QHBoxLayout(self)
        row.setContentsMargins(10,0,4,0)
        row.setSpacing(5)

        dot = QLabel("●")
        dot.setStyleSheet(f"color:{color};font-size:9px;")
        dot.setFixedWidth(12)
        row.addWidget(dot)

        self._name = QLabel(label)
        self._name.setStyleSheet(f"color:{P['text']};font-size:11px;font-weight:600;")
        row.addWidget(self._name)
        row.addStretch()

        self._val = QLabel("—")
        self._val.setStyleSheet(
            f"color:{color};font-family:'Courier New',monospace;font-size:13px;font-weight:700;")
        row.addWidget(self._val)

        self._eye = QToolButton()
        self._eye.setText("👁")
        self._eye.setFixedSize(22,22)
        self._eye.setToolTip("Hide")
        self._eye.setStyleSheet(
            f"QToolButton{{color:{P['dim']};border:none;font-size:11px;}}"
            f"QToolButton:hover{{color:{P['yellow']};}}")
        self._eye.clicked.connect(self._toggle_vis)
        row.addWidget(self._eye)

        rm = QToolButton()
        rm.setText("✕")
        rm.setFixedSize(22,22)
        rm.setStyleSheet(
            f"QToolButton{{color:{P['dim']};border:none;font-size:11px;}}"
            f"QToolButton:hover{{color:{P['accent2']};}}")
        rm.clicked.connect(lambda: self.remove_requested.emit(self.key))
        row.addWidget(rm)

    def _toggle_vis(self):
        self._vis = not self._vis
        if self._vis:
            self._eye.setText("👁"); self._eye.setToolTip("Hide")
            self.setStyleSheet(self._style_on)
            self._val.setStyleSheet(
                f"color:{self.color};font-family:'Courier New',monospace;font-size:13px;font-weight:700;")
            self.show_requested.emit(self.key)
        else:
            self._eye.setText("◌"); self._eye.setToolTip("Show")
            self.setStyleSheet(self._style_off)
            self._val.setStyleSheet(
                f"color:{P['dim']};font-family:'Courier New',monospace;font-size:13px;")
            self.hide_requested.emit(self.key)

    def update_value(self, value, unit):
        if self._vis:
            self._val.setText(f"{value:.2f} {unit}".strip())

    def mousePressEvent(self, event):
        self.clicked.emit(self.key)
        super().mousePressEvent(event)


# ── Plot widget factory ───────────────────────────────────────────────────────
def make_plot_widget():
    pw = pg.PlotWidget()
    pw.setBackground(P["bg"])
    pw.showGrid(x=True, y=True, alpha=0.15)
    pw.getAxis("bottom").setLabel("Time", "s")
    pw.setMenuEnabled(False)
    pw.setMouseEnabled(x=True, y=True)
    return pw


# ── Main window ───────────────────────────────────────────────────────────────
class OBDScope(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("OBD Scope")
        self.resize(1280, 760)

        self._custom_pids = load_custom_pids()
        self._worker = OBDWorker()
        self._worker.data_ready.connect(self._on_data)
        self._worker.status_changed.connect(self._on_status)

        # key -> {label, color, unit, cmd, data,
        #         curve_tab, plot_tab, curve_overlay, strip, visible}
        self._channels: dict[str, dict] = {}
        self._tab_mode = True

        self._build_ui()
        self._apply_theme()

        self._timer = QTimer()
        self._timer.timeout.connect(self._refresh_plots)
        self._timer.start(33)

        self._last_t = time.time()
        self._frames = 0

    # ── Build ─────────────────────────────────────────────────────────────
    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(0,0,0,0)
        root.setSpacing(0)

        # Toolbar
        tb = QFrame(); tb.setObjectName("toolbar"); tb.setFixedHeight(46)
        tb_row = QHBoxLayout(tb); tb_row.setContentsMargins(14,0,14,0); tb_row.setSpacing(10)

        title = QLabel("OBD  Scope"); title.setObjectName("title")
        tb_row.addWidget(title)

        vsep = QFrame(); vsep.setFrameShape(QFrame.Shape.VLine)
        vsep.setStyleSheet(f"color:{P['border']};max-height:24px;")
        tb_row.addWidget(vsep)

        self._mode_btn = QPushButton("⊞  Overlay")
        self._mode_btn.setObjectName("secondary_btn")
        self._mode_btn.setFixedWidth(115)
        self._mode_btn.setToolTip("Switch between Tab and Overlay view")
        self._mode_btn.clicked.connect(self._toggle_mode)
        tb_row.addWidget(self._mode_btn)

        self._pause_btn = QPushButton("⏸  Pause")
        self._pause_btn.setObjectName("secondary_btn")
        self._pause_btn.setCheckable(True)
        self._pause_btn.setFixedWidth(90)
        tb_row.addWidget(self._pause_btn)

        tb_row.addWidget(QLabel("Window:"))
        self._window_combo = QComboBox()
        for w in ["5 s","10 s","30 s","60 s","120 s"]:
            self._window_combo.addItem(w)
        self._window_combo.setCurrentIndex(1)
        self._window_combo.setFixedWidth(72)
        tb_row.addWidget(self._window_combo)

        tb_row.addStretch()
        self._fps_lbl = QLabel("fps: —"); self._fps_lbl.setObjectName("dim_lbl")
        tb_row.addWidget(self._fps_lbl)
        root.addWidget(tb)

        # Splitter
        self._splitter = QSplitter(Qt.Orientation.Horizontal)
        self._splitter.setHandleWidth(5)
        self._splitter.setChildrenCollapsible(False)
        root.addWidget(self._splitter, 1)

        # Sidebar
        sidebar = QFrame(); sidebar.setObjectName("sidebar"); sidebar.setMinimumWidth(160)
        sb = QVBoxLayout(sidebar); sb.setContentsMargins(10,12,10,12); sb.setSpacing(8)

        conn_grp = QGroupBox("Connection"); conn_grp.setObjectName("groupbox")
        cg = QVBoxLayout(conn_grp)
        self._port_combo = QComboBox(); self._port_combo.setEditable(True)
        for p in ["/dev/ttyUSB0","/dev/ttyUSB1","/dev/ttyACM0"]:
            self._port_combo.addItem(p)
        cg.addWidget(self._port_combo)
        btn_connect = QPushButton("Connect"); btn_connect.setObjectName("primary_btn")
        btn_connect.clicked.connect(self._connect)
        cg.addWidget(btn_connect)
        btn_demo = QPushButton("Demo Mode"); btn_demo.setObjectName("secondary_btn")
        btn_demo.clicked.connect(lambda: self._worker.connect_demo())
        cg.addWidget(btn_demo)
        self._status_lbl = QLabel("Not connected")
        self._status_lbl.setObjectName("status_lbl"); self._status_lbl.setWordWrap(True)
        cg.addWidget(self._status_lbl)
        sb.addWidget(conn_grp)

        ch_grp = QGroupBox("Channels"); ch_grp.setObjectName("groupbox")
        cg2 = QVBoxLayout(ch_grp)
        add_btn = QPushButton("+ Add Channel"); add_btn.setObjectName("primary_btn")
        add_btn.clicked.connect(self._add_channel_dialog)
        cg2.addWidget(add_btn)

        scroll = QScrollArea(); scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setStyleSheet("QScrollArea{border:none;background:transparent;}")
        self._strips_container = QWidget()
        self._strips_layout = QVBoxLayout(self._strips_container)
        self._strips_layout.setContentsMargins(0,0,0,0); self._strips_layout.setSpacing(3)
        self._strips_layout.addStretch()
        scroll.setWidget(self._strips_container)
        cg2.addWidget(scroll)
        sb.addWidget(ch_grp, 1)
        self._splitter.addWidget(sidebar)

        # Plot area
        plot_frame = QFrame(); plot_frame.setObjectName("plot_frame")
        pf = QVBoxLayout(plot_frame); pf.setContentsMargins(0,0,0,0); pf.setSpacing(0)

        self._stack = QStackedWidget()

        # Tab widget (stack page 0)
        self._tab_widget = QTabWidget()
        self._tab_widget.setObjectName("tab_widget")
        self._tab_widget.setMovable(True)
        self._empty_label = QLabel("← Add a channel to get started")
        self._empty_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._empty_label.setStyleSheet(f"color:{P['dim']};font-size:14px;")
        self._tab_widget.addTab(self._empty_label, "  —  ")
        self._stack.addWidget(self._tab_widget)

        # Overlay plot (stack page 1)
        self._overlay_plot = make_plot_widget()
        self._stack.addWidget(self._overlay_plot)

        pf.addWidget(self._stack, 1)
        self._splitter.addWidget(plot_frame)
        self._splitter.setSizes([240, 1000])

    # ── Theme ─────────────────────────────────────────────────────────────
    def _apply_theme(self):
        self.setStyleSheet(f"""
        QMainWindow, QWidget {{
            background:{P['bg']}; color:{P['text']};
            font-family:'JetBrains Mono','Fira Mono','Courier New',monospace;
            font-size:12px;
        }}
        #toolbar {{
            background:{P['panel']};
            border-bottom:1px solid {P['border']};
        }}
        #title {{
            font-size:17px; font-weight:800;
            color:{P['accent']}; letter-spacing:3px;
        }}
        #sidebar {{
            background:{P['panel']};
            border-right:1px solid {P['border']};
        }}
        #groupbox {{
            font-size:10px; font-weight:700; color:{P['dim']};
            letter-spacing:1px; border:1px solid {P['border']};
            border-radius:6px; margin-top:6px; padding-top:8px;
        }}
        #groupbox::title {{ subcontrol-origin:margin; left:8px; padding:0 4px; }}
        QComboBox, QLineEdit {{
            background:{P['bg']}; border:1px solid {P['border']};
            border-radius:4px; padding:4px 8px; color:{P['text']};
            selection-background-color:{P['accent']};
        }}
        QComboBox:focus, QLineEdit:focus {{ border-color:{P['accent']}; }}
        QComboBox QAbstractItemView {{
            background:{P['panel']}; border:1px solid {P['border']};
            selection-background-color:{P['accent']}; color:{P['text']};
        }}
        #primary_btn {{
            background:{P['accent']}; color:#000; border:none;
            border-radius:5px; padding:6px 12px; font-weight:700; font-size:12px;
        }}
        #primary_btn:hover {{ background:#33ecff; }}
        #primary_btn:pressed {{ background:#00b8cc; }}
        #secondary_btn {{
            background:transparent; color:{P['text']};
            border:1px solid {P['border']}; border-radius:5px;
            padding:5px 10px; font-size:12px;
        }}
        #secondary_btn:hover {{ border-color:{P['accent']}; color:{P['accent']}; }}
        #secondary_btn:checked {{
            background:{P['accent2']}; color:#fff; border-color:{P['accent2']};
        }}
        #status_lbl {{ color:{P['dim']}; font-size:11px; }}
        #dim_lbl    {{ color:{P['dim']}; font-size:11px; }}
        QTabWidget::pane {{ border:none; background:{P['bg']}; }}
        QTabBar {{ background:{P['panel']}; }}
        QTabBar::tab {{
            background:{P['panel']}; color:{P['dim']};
            border:none; border-bottom:2px solid transparent;
            padding:7px 18px; font-size:11px; font-weight:600;
        }}
        QTabBar::tab:selected {{ color:{P['accent']}; border-bottom:2px solid {P['accent']}; background:{P['bg']}; }}
        QTabBar::tab:hover {{ color:{P['text']}; }}
        QSplitter::handle {{ background:{P['border']}; }}
        QScrollBar:vertical {{ background:{P['panel']}; width:5px; border-radius:3px; }}
        QScrollBar::handle:vertical {{ background:{P['border']}; border-radius:3px; }}
        QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height:0; }}
        #plot_frame {{ background:{P['bg']}; }}
        """)

    # ── Mode toggle ───────────────────────────────────────────────────────
    def _toggle_mode(self):
        self._tab_mode = not self._tab_mode
        if self._tab_mode:
            self._mode_btn.setText("⊞  Overlay")
            self._stack.setCurrentIndex(0)
        else:
            self._mode_btn.setText("⊟  Tabs")
            self._stack.setCurrentIndex(1)
            self._rebuild_overlay()

    def _rebuild_overlay(self):
        self._overlay_plot.clear()
        for key, ch in self._channels.items():
            if ch["visible"]:
                pen = pg.mkPen(color=ch["color"], width=2)
                ch["curve_overlay"] = self._overlay_plot.plot(pen=pen, name=ch["label"])
            else:
                ch["curve_overlay"] = None

    # ── Connection ────────────────────────────────────────────────────────
    def _connect(self):
        self._worker.connect(self._port_combo.currentText().strip())

    def _on_status(self, msg, ok):
        self._status_lbl.setText(msg)
        self._status_lbl.setStyleSheet(
            f"color:{P['green'] if ok else P['accent2']};font-size:11px;")

    # ── Data ──────────────────────────────────────────────────────────────
    def _on_data(self, key, value):
        if key not in self._channels: return
        ch = self._channels[key]
        ch["data"].append(value)
        ch["strip"].update_value(value, ch["unit"])

    # ── Plot refresh ──────────────────────────────────────────────────────
    def _refresh_plots(self):
        if self._pause_btn.isChecked(): return

        w_s = float(self._window_combo.currentText().replace(" s",""))
        n   = min(int(w_s / 0.05), HISTORY_LEN)

        for key, ch in self._channels.items():
            if not ch["visible"]: continue
            raw = list(ch["data"])[-n:]
            if not raw: continue
            x = np.linspace(-len(raw)*0.05, 0, len(raw))
            y = np.array(raw, dtype=float)
            if self._tab_mode:
                if ch.get("curve_tab"): ch["curve_tab"].setData(x, y)
            else:
                if ch.get("curve_overlay"): ch["curve_overlay"].setData(x, y)

        self._frames += 1
        now = time.time()
        dt  = now - self._last_t
        if dt >= 1.0:
            self._fps_lbl.setText(f"fps: {self._frames/dt:.0f}")
            self._frames = 0; self._last_t = now

    # ── Add channel ───────────────────────────────────────────────────────
    def _add_channel_dialog(self):
        color_hint = TRACE_COLORS[len(self._channels) % len(TRACE_COLORS)]
        dlg = AddChannelDialog(self._custom_pids, list(self._channels.keys()),
                               color_hint, self)
        if dlg.exec() != QDialog.DialogCode.Accepted: return
        result = dlg.get_result()
        if result is None:
            QMessageBox.warning(self, "No selection", "Please select or define a PID.")
            return
        key, label, cmd, color, unit = result
        if key in self._channels:
            QMessageBox.information(self, "Already added", f"'{label}' is already active.")
            return
        self._add_channel(key, label, cmd, color, unit)

    def _add_channel(self, key, label, cmd, color, unit):
        pen = pg.mkPen(color=color, width=2)

        # Tab plot
        tab_plot  = make_plot_widget()
        curve_tab = tab_plot.plot(pen=pen, name=label)

        if self._tab_widget.count()==1 and self._tab_widget.widget(0) is self._empty_label:
            self._tab_widget.removeTab(0)
        tab_idx = self._tab_widget.addTab(tab_plot, label)
        self._tab_widget.tabBar().setTabTextColor(tab_idx, QColor(color))

        # Overlay curve
        curve_ov = self._overlay_plot.plot(pen=pen, name=label)

        # Strip
        strip = ChannelStrip(key, label, color, unit)
        strip.remove_requested.connect(self._remove_channel)
        strip.hide_requested.connect(self._hide_channel)
        strip.show_requested.connect(self._show_channel)
        strip.clicked.connect(self._strip_clicked)
        self._strips_layout.insertWidget(self._strips_layout.count()-1, strip)

        self._channels[key] = {
            "label": label, "color": color, "unit": unit, "cmd": cmd,
            "data": collections.deque(maxlen=HISTORY_LEN),
            "curve_tab": curve_tab, "plot_tab": tab_plot,
            "curve_overlay": curve_ov,
            "strip": strip, "visible": True,
        }

        if cmd is not None:
            self._worker.add_channel(key, cmd)

        if self._tab_mode:
            self._tab_widget.setCurrentIndex(tab_idx)

    # ── Hide ──────────────────────────────────────────────────────────────
    def _hide_channel(self, key):
        ch = self._channels.get(key)
        if not ch: return
        ch["visible"] = False

        if self._tab_mode:
            idx = self._tab_widget.indexOf(ch["plot_tab"])
            if idx >= 0:
                self._tab_widget.removeTab(idx)
            if self._tab_widget.count() == 0:
                self._tab_widget.addTab(self._empty_label, "  —  ")
        else:
            if ch.get("curve_overlay"):
                try: self._overlay_plot.removeItem(ch["curve_overlay"])
                except Exception: pass
                ch["curve_overlay"] = None

    # ── Show ──────────────────────────────────────────────────────────────
    def _show_channel(self, key):
        ch = self._channels.get(key)
        if not ch: return
        ch["visible"] = True

        if self._tab_mode:
            if self._tab_widget.count()==1 and self._tab_widget.widget(0) is self._empty_label:
                self._tab_widget.removeTab(0)
            idx = self._tab_widget.addTab(ch["plot_tab"], ch["label"])
            self._tab_widget.tabBar().setTabTextColor(idx, QColor(ch["color"]))
            self._tab_widget.setCurrentIndex(idx)
        else:
            pen = pg.mkPen(color=ch["color"], width=2)
            ch["curve_overlay"] = self._overlay_plot.plot(pen=pen, name=ch["label"])

    # ── Strip click → focus tab ───────────────────────────────────────────
    def _strip_clicked(self, key):
        ch = self._channels.get(key)
        if not ch or not ch["visible"] or not self._tab_mode: return
        idx = self._tab_widget.indexOf(ch["plot_tab"])
        if idx >= 0:
            self._tab_widget.setCurrentIndex(idx)

    # ── Remove ────────────────────────────────────────────────────────────
    def _remove_channel(self, key):
        ch = self._channels.pop(key, None)
        if not ch: return
        idx = self._tab_widget.indexOf(ch["plot_tab"])
        if idx >= 0:
            self._tab_widget.removeTab(idx)
        if self._tab_widget.count() == 0:
            self._tab_widget.addTab(self._empty_label, "  —  ")
        if ch.get("curve_overlay"):
            try: self._overlay_plot.removeItem(ch["curve_overlay"])
            except Exception: pass
        ch["strip"].deleteLater()
        self._worker.remove_channel(key)

    def closeEvent(self, event):
        self._worker.disconnect()
        super().closeEvent(event)


# ── CLI test mode ─────────────────────────────────────────────────────────────
TEST_PIDS = [
    ("RPM",            obd.commands.RPM),
    ("Speed",          obd.commands.SPEED),
    ("Coolant Temp",   obd.commands.COOLANT_TEMP),
    ("Throttle Pos",   obd.commands.THROTTLE_POS),
    ("Engine Load",    obd.commands.ENGINE_LOAD),
    ("Intake Air Temp",obd.commands.INTAKE_TEMP),
]


def run_test(device: str) -> int:
    print(f"[test] Connecting to {device} ...")
    try:
        conn = obd.OBD(portstr=device, fast=False, timeout=3)
    except Exception as exc:
        print(f"[test] Exception during connect: {exc}")
        return 1

    if not conn.is_connected():
        print("[test] Connection failed — check device path and ELM327 adapter.")
        return 1

    print(f"[test] Connected.  Protocol: {conn.protocol_name()}\n")

    for label, cmd in TEST_PIDS:
        try:
            resp = conn.query(cmd)
            if resp.is_null():
                print(f"  {label:<20} null / not supported")
            else:
                v = resp.value
                val = float(v.magnitude) if hasattr(v, "magnitude") else float(v)
                unit = str(v.units) if hasattr(v, "units") else ""
                print(f"  {label:<20} {val:.2f} {unit}".rstrip())
        except Exception as exc:
            print(f"  {label:<20} error: {exc}")

    conn.close()
    print("\n[test] Done — connection closed cleanly.")
    return 0


# ── Entry ─────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="OBD Scope — ELM327 PID graphing tool",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="  python main.py --test --device /dev/ttyUSB0",
    )
    parser.add_argument(
        "--test", action="store_true",
        help="headless connection test: connect, read PIDs, exit",
    )
    parser.add_argument(
        "--device", metavar="PATH",
        help="serial device path (required with --test)",
    )
    args, qt_argv = parser.parse_known_args()

    if args.test:
        if not args.device:
            parser.error("--test requires --device PATH")
        sys.exit(run_test(args.device))

    app = QApplication([sys.argv[0]] + qt_argv)
    app.setApplicationName("OBD Scope")
    app.setStyle("Fusion")

    pal = QPalette()
    pal.setColor(QPalette.ColorRole.Window,          QColor(P["bg"]))
    pal.setColor(QPalette.ColorRole.WindowText,      QColor(P["text"]))
    pal.setColor(QPalette.ColorRole.Base,            QColor(P["panel"]))
    pal.setColor(QPalette.ColorRole.AlternateBase,   QColor(P["bg"]))
    pal.setColor(QPalette.ColorRole.Button,          QColor(P["panel"]))
    pal.setColor(QPalette.ColorRole.ButtonText,      QColor(P["text"]))
    pal.setColor(QPalette.ColorRole.Highlight,       QColor(P["accent"]))
    pal.setColor(QPalette.ColorRole.HighlightedText, QColor("#000"))
    app.setPalette(pal)

    pg.setConfigOptions(antialias=True, foreground=P["text"])

    win = OBDScope()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()