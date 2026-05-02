#!/usr/bin/env python3
"""
OBD Scope — Live ELM327 PID graphing tool
Designed for Linux + PyQtGraph smooth rendering
"""

import sys
import time
import json
import threading
import collections
import os

import obd
from obd import OBDCommand
from obd.protocols import ECU
import obd.decoders as decoders

from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QComboBox, QLineEdit, QDialog, QDialogButtonBox,
    QFormLayout, QColorDialog, QMessageBox, QFrame, QScrollArea,
    QSizePolicy, QSpacerItem, QListWidget, QListWidgetItem, QToolButton,
    QSplitter, QGroupBox
)
from PyQt6.QtCore import Qt, QTimer, pyqtSignal, QObject
from PyQt6.QtGui import QColor, QFont, QPalette, QIcon

import pyqtgraph as pg
import numpy as np

# ── Colour palette ──────────────────────────────────────────────────────────
PALETTE = {
    "bg":        "#0d0f14",
    "panel":     "#13161e",
    "border":    "#1e2230",
    "accent":    "#00e5ff",
    "accent2":   "#ff4757",
    "text":      "#c8cdd8",
    "text_dim":  "#555e72",
    "green":     "#39ff84",
    "yellow":    "#f7c948",
}

TRACE_COLORS = [
    "#00e5ff", "#39ff84", "#ff4757", "#f7c948",
    "#b388ff", "#ff6e40", "#18ffff", "#ea80fc",
]

HISTORY_LEN = 500   # samples kept per channel

# ── Built-in standard PIDs ───────────────────────────────────────────────────
STANDARD_PIDS = [
    ("RPM",              obd.commands.RPM),
    ("Speed (km/h)",     obd.commands.SPEED),
    ("Coolant Temp",     obd.commands.COOLANT_TEMP),
    ("Intake Air Temp",  obd.commands.INTAKE_TEMP),
    ("Throttle Pos",     obd.commands.THROTTLE_POS),
    ("Engine Load",      obd.commands.ENGINE_LOAD),
    ("MAF",              obd.commands.MAF),
    ("Short Fuel Trim 1",obd.commands.SHORT_FUEL_TRIM_1),
    ("Long Fuel Trim 1", obd.commands.LONG_FUEL_TRIM_1),
    ("O2 B1S1 Voltage",  obd.commands.O2_B1S1),
    ("O2 B1S2 Voltage",  obd.commands.O2_B1S2),
    ("Fuel Pressure",    obd.commands.FUEL_PRESSURE),
    ("Barometric Press", obd.commands.BAROMETRIC_PRESSURE),
    ("Timing Advance",   obd.commands.TIMING_ADVANCE),
    ("Run Time",         obd.commands.RUN_TIME),
]

CUSTOM_PIDS_FILE = os.path.expanduser("~/.config/obd_scope_custom_pids.json")


# ── Custom PID storage ───────────────────────────────────────────────────────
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
    """Build an OBDCommand for a raw mode-01 PID."""
    pid_int = int(pid_hex, 16)
    cmd = OBDCommand(
        name,
        f"Custom: {name}",
        b"01" + f"{pid_int:02X}".encode(),
        0,
        decoders.raw_string,
        ECU.ENGINE,
        True,
    )
    return cmd


# ── OBD worker thread ────────────────────────────────────────────────────────
class OBDWorker(QObject):
    data_ready   = pyqtSignal(str, float)   # (channel_key, value)
    status_changed = pyqtSignal(str, bool)  # (message, connected)

    def __init__(self):
        super().__init__()
        self._conn = None
        self._active_channels: dict[str, object] = {}  # key -> OBDCommand
        self._lock = threading.Lock()
        self._running = False
        self._thread = None

    # ── public API (called from GUI thread) ──────────────────────────────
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
        self._conn = None   # will use demo mode
        self.status_changed.emit("Demo mode (no adapter)", True)
        self._start_loop()

    def disconnect(self):
        self._running = False
        if self._conn:
            self._conn.close()
            self._conn = None
        self.status_changed.emit("Disconnected", False)

    def add_channel(self, key, cmd):
        with self._lock:
            self._active_channels[key] = cmd

    def remove_channel(self, key):
        with self._lock:
            self._active_channels.pop(key, None)

    # ── internal ─────────────────────────────────────────────────────────
    def _start_loop(self):
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        demo_t = 0.0
        while self._running:
            with self._lock:
                channels = dict(self._active_channels)

            for key, cmd in channels.items():
                value = self._query(cmd, demo_t)
                if value is not None:
                    self.data_ready.emit(key, value)

            demo_t += 0.1
            time.sleep(0.05)

    def _query(self, cmd, demo_t):
        if self._conn is None:
            # Demo: synthesize plausible waveforms
            name = cmd.name if hasattr(cmd, "name") else str(cmd)
            if "RPM" in name:
                return 800 + 600 * abs(np.sin(demo_t * 0.3)) + np.random.normal(0, 10)
            if "SPEED" in name or "Speed" in name:
                return 60 + 20 * np.sin(demo_t * 0.1)
            if "TEMP" in name or "Temp" in name:
                return 85 + 5 * np.sin(demo_t * 0.05)
            if "THROTTLE" in name or "Throttle" in name:
                return 15 + 10 * abs(np.sin(demo_t * 0.4))
            if "LOAD" in name or "Load" in name:
                return 30 + 20 * abs(np.sin(demo_t * 0.25))
            if "MAF" in name:
                return 5 + 3 * abs(np.sin(demo_t * 0.3))
            if "FUEL" in name or "Trim" in name or "trim" in name:
                return np.random.normal(0, 2)
            if "O2" in name:
                return 0.45 + 0.4 * np.sin(demo_t * 2)
            return 50 + 20 * np.sin(demo_t * 0.2) + np.random.normal(0, 1)
        try:
            resp = self._conn.query(cmd)
            if resp.is_null():
                return None
            val = resp.value
            # Extract numeric magnitude
            if hasattr(val, "magnitude"):
                return float(val.magnitude)
            return float(val)
        except Exception:
            return None


# ── Add-channel dialog ───────────────────────────────────────────────────────
class AddChannelDialog(QDialog):
    def __init__(self, custom_pids, existing_keys, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Add Channel")
        self.setModal(True)
        self.setMinimumWidth(380)
        self._selected_color = TRACE_COLORS[len(existing_keys) % len(TRACE_COLORS)]
        self._custom_pids = custom_pids

        layout = QVBoxLayout(self)
        layout.setSpacing(12)

        # ── PID source tabs ──────────────────────────────────────────────
        tab_row = QHBoxLayout()
        self._btn_std = QPushButton("Standard PIDs")
        self._btn_cus = QPushButton("Custom PIDs")
        self._btn_new = QPushButton("+ New Custom")
        for b in (self._btn_std, self._btn_cus, self._btn_new):
            b.setCheckable(True)
            b.setFixedHeight(30)
            tab_row.addWidget(b)
        layout.addLayout(tab_row)

        self._btn_std.setChecked(True)
        self._btn_std.clicked.connect(lambda: self._switch_tab(0))
        self._btn_cus.clicked.connect(lambda: self._switch_tab(1))
        self._btn_new.clicked.connect(lambda: self._switch_tab(2))

        # ── Standard PID list ────────────────────────────────────────────
        self._std_list = QListWidget()
        for label, _ in STANDARD_PIDS:
            if label not in existing_keys:
                self._std_list.addItem(label)
        layout.addWidget(self._std_list)

        # ── Custom PID list ──────────────────────────────────────────────
        self._cus_list = QListWidget()
        self._refresh_custom_list()
        layout.addWidget(self._cus_list)
        self._cus_list.hide()

        # ── New custom form ──────────────────────────────────────────────
        self._new_form = QWidget()
        fl = QFormLayout(self._new_form)
        self._new_name = QLineEdit(); self._new_name.setPlaceholderText("e.g. Boost Pressure")
        self._new_pid  = QLineEdit(); self._new_pid.setPlaceholderText("hex e.g. 0B")
        self._new_unit = QLineEdit(); self._new_unit.setPlaceholderText("e.g. kPa  (optional)")
        fl.addRow("Name",  self._new_name)
        fl.addRow("PID",   self._new_pid)
        fl.addRow("Unit",  self._new_unit)
        layout.addWidget(self._new_form)
        self._new_form.hide()

        # ── Colour picker ────────────────────────────────────────────────
        color_row = QHBoxLayout()
        color_row.addWidget(QLabel("Trace colour:"))
        self._color_btn = QPushButton()
        self._color_btn.setFixedSize(60, 24)
        self._update_color_btn()
        self._color_btn.clicked.connect(self._pick_color)
        color_row.addWidget(self._color_btn)
        color_row.addStretch()
        layout.addLayout(color_row)

        # ── Buttons ──────────────────────────────────────────────────────
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _switch_tab(self, idx):
        self._btn_std.setChecked(idx == 0)
        self._btn_cus.setChecked(idx == 1)
        self._btn_new.setChecked(idx == 2)
        self._std_list.setVisible(idx == 0)
        self._cus_list.setVisible(idx == 1)
        self._new_form.setVisible(idx == 2)

    def _refresh_custom_list(self):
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
            f"background-color:{self._selected_color};border-radius:4px;border:1px solid #333;"
        )

    def get_result(self):
        """Returns (key, label, command_or_None, color, unit) or None."""
        color = self._selected_color

        # New custom PID
        if self._btn_new.isChecked():
            name = self._new_name.text().strip()
            pid  = self._new_pid.text().strip().upper().lstrip("0x").lstrip("0X")
            unit = self._new_unit.text().strip()
            if not name or not pid:
                return None
            entry = {"name": name, "pid": pid, "unit": unit}
            # save if not already present
            if not any(p["pid"] == pid for p in self._custom_pids):
                self._custom_pids.append(entry)
                save_custom_pids(self._custom_pids)
            cmd = make_custom_command(name, pid)
            return (f"custom_{pid}", name, cmd, color, unit)

        # Existing custom PID
        if self._btn_cus.isChecked():
            row = self._cus_list.currentRow()
            if row < 0:
                return None
            p = self._custom_pids[row]
            cmd = make_custom_command(p["name"], p["pid"])
            return (f"custom_{p['pid']}", p["name"], cmd, color, p.get("unit", ""))

        # Standard PID
        sel = self._std_list.selectedItems()
        if not sel:
            return None
        label = sel[0].text()
        for lbl, cmd in STANDARD_PIDS:
            if lbl == label:
                return (label, label, cmd, color, "")
        return None


# ── Channel strip (label + live value) ──────────────────────────────────────
class ChannelStrip(QFrame):
    remove_requested = pyqtSignal(str)

    def __init__(self, key, label, color, unit, parent=None):
        super().__init__(parent)
        self.key = key
        self.unit = unit
        self.setFixedHeight(46)
        self.setStyleSheet(
            f"QFrame{{background:{PALETTE['panel']};border-radius:6px;"
            f"border-left:3px solid {color};margin-bottom:2px;}}"
        )
        row = QHBoxLayout(self)
        row.setContentsMargins(10, 0, 6, 0)

        dot = QLabel("●")
        dot.setStyleSheet(f"color:{color};font-size:10px;")
        row.addWidget(dot)

        self._name_lbl = QLabel(label)
        self._name_lbl.setStyleSheet(f"color:{PALETTE['text']};font-size:12px;font-weight:600;")
        row.addWidget(self._name_lbl)
        row.addStretch()

        self._val_lbl = QLabel("—")
        self._val_lbl.setStyleSheet(
            f"color:{color};font-family:'Courier New',monospace;font-size:15px;font-weight:700;"
        )
        row.addWidget(self._val_lbl)

        rm = QToolButton()
        rm.setText("✕")
        rm.setFixedSize(22, 22)
        rm.setStyleSheet(
            f"QToolButton{{color:{PALETTE['text_dim']};border:none;font-size:12px;}}"
            f"QToolButton:hover{{color:{PALETTE['accent2']};}}"
        )
        rm.clicked.connect(lambda: self.remove_requested.emit(self.key))
        row.addWidget(rm)

    def update_value(self, value, unit):
        self._val_lbl.setText(f"{value:.2f} {unit}".strip())


# ── Main window ──────────────────────────────────────────────────────────────
class OBDScope(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("OBD Scope")
        self.resize(1200, 720)
        self._custom_pids = load_custom_pids()
        self._worker = OBDWorker()
        self._worker.data_ready.connect(self._on_data)
        self._worker.status_changed.connect(self._on_status)

        # channel state
        self._channels: dict[str, dict] = {}   # key -> {curve, data, strip, color, unit}

        self._build_ui()
        self._apply_theme()

        self._timer = QTimer()
        self._timer.timeout.connect(self._refresh_plots)
        self._timer.start(33)   # ~30 fps redraws

    # ── UI construction ───────────────────────────────────────────────────
    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # ── Left sidebar ─────────────────────────────────────────────────
        sidebar = QFrame()
        sidebar.setFixedWidth(260)
        sidebar.setObjectName("sidebar")
        sb_layout = QVBoxLayout(sidebar)
        sb_layout.setContentsMargins(12, 14, 12, 14)
        sb_layout.setSpacing(10)

        # Title
        title = QLabel("OBD\nScope")
        title.setObjectName("title")
        sb_layout.addWidget(title)

        sep = QFrame(); sep.setFrameShape(QFrame.Shape.HLine)
        sep.setStyleSheet(f"color:{PALETTE['border']};")
        sb_layout.addWidget(sep)

        # Connection group
        conn_grp = QGroupBox("Connection")
        conn_grp.setObjectName("groupbox")
        cg = QVBoxLayout(conn_grp)

        port_row = QHBoxLayout()
        self._port_combo = QComboBox()
        self._port_combo.setEditable(True)
        for p in ["/dev/ttyUSB0", "/dev/ttyUSB1", "/dev/ttyACM0"]:
            self._port_combo.addItem(p)
        port_row.addWidget(self._port_combo)
        cg.addLayout(port_row)

        self._connect_btn = QPushButton("Connect")
        self._connect_btn.setObjectName("primary_btn")
        self._connect_btn.clicked.connect(self._connect)
        cg.addWidget(self._connect_btn)

        self._demo_btn = QPushButton("Demo Mode")
        self._demo_btn.setObjectName("secondary_btn")
        self._demo_btn.clicked.connect(lambda: self._worker.connect_demo())
        cg.addWidget(self._demo_btn)

        self._status_lbl = QLabel("Not connected")
        self._status_lbl.setObjectName("status_lbl")
        self._status_lbl.setWordWrap(True)
        cg.addWidget(self._status_lbl)
        sb_layout.addWidget(conn_grp)

        # Channels group
        ch_grp = QGroupBox("Channels")
        ch_grp.setObjectName("groupbox")
        cg2 = QVBoxLayout(ch_grp)

        self._add_ch_btn = QPushButton("+ Add Channel")
        self._add_ch_btn.setObjectName("primary_btn")
        self._add_ch_btn.clicked.connect(self._add_channel_dialog)
        cg2.addWidget(self._add_ch_btn)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setStyleSheet("QScrollArea{border:none;background:transparent;}")
        self._strips_container = QWidget()
        self._strips_layout = QVBoxLayout(self._strips_container)
        self._strips_layout.setContentsMargins(0, 0, 0, 0)
        self._strips_layout.setSpacing(4)
        self._strips_layout.addStretch()
        scroll.setWidget(self._strips_container)
        cg2.addWidget(scroll)
        sb_layout.addWidget(ch_grp, 1)

        root.addWidget(sidebar)

        # ── Plot area ────────────────────────────────────────────────────
        plot_frame = QFrame()
        plot_frame.setObjectName("plot_frame")
        pf_layout = QVBoxLayout(plot_frame)
        pf_layout.setContentsMargins(12, 12, 12, 12)
        pf_layout.setSpacing(8)

        # Toolbar row
        toolbar = QHBoxLayout()
        self._pause_btn = QPushButton("⏸ Pause")
        self._pause_btn.setObjectName("secondary_btn")
        self._pause_btn.setCheckable(True)
        self._pause_btn.setFixedWidth(90)
        toolbar.addWidget(self._pause_btn)

        toolbar.addWidget(QLabel("Window:"))
        self._window_combo = QComboBox()
        for w in ["5 s", "10 s", "30 s", "60 s", "120 s"]:
            self._window_combo.addItem(w)
        self._window_combo.setCurrentIndex(1)
        self._window_combo.setFixedWidth(70)
        toolbar.addWidget(self._window_combo)

        toolbar.addStretch()
        self._fps_lbl = QLabel("fps: —")
        self._fps_lbl.setObjectName("fps_lbl")
        toolbar.addWidget(self._fps_lbl)
        pf_layout.addLayout(toolbar)

        # pyqtgraph plot widget
        pg.setConfigOptions(antialias=True, foreground=PALETTE["text"])
        self._plot_widget = pg.PlotWidget()
        self._plot_widget.setBackground(PALETTE["bg"])
        self._plot_widget.showGrid(x=True, y=True, alpha=0.15)
        self._plot_widget.getAxis("bottom").setLabel("Time", "s")
        self._plot_widget.getAxis("left").setLabel("Value")
        self._plot_widget.setMenuEnabled(False)
        self._plot_widget.setMouseEnabled(x=True, y=True)
        pf_layout.addWidget(self._plot_widget, 1)

        root.addWidget(plot_frame, 1)

        self._last_frame_t = time.time()
        self._frame_count = 0

    def _apply_theme(self):
        self.setStyleSheet(f"""
            QMainWindow, QWidget {{
                background: {PALETTE['bg']};
                color: {PALETTE['text']};
                font-family: 'JetBrains Mono', 'Fira Mono', 'Courier New', monospace;
                font-size: 12px;
            }}
            #sidebar {{
                background: {PALETTE['panel']};
                border-right: 1px solid {PALETTE['border']};
            }}
            #title {{
                font-size: 26px;
                font-weight: 800;
                color: {PALETTE['accent']};
                letter-spacing: 2px;
                line-height: 1.1;
                padding: 4px 0;
            }}
            #groupbox {{
                font-size: 10px;
                font-weight: 700;
                color: {PALETTE['text_dim']};
                text-transform: uppercase;
                letter-spacing: 1px;
                border: 1px solid {PALETTE['border']};
                border-radius: 6px;
                margin-top: 6px;
                padding-top: 8px;
            }}
            #groupbox::title {{
                subcontrol-origin: margin;
                left: 8px;
                padding: 0 4px;
            }}
            QComboBox, QLineEdit {{
                background: {PALETTE['bg']};
                border: 1px solid {PALETTE['border']};
                border-radius: 4px;
                padding: 4px 8px;
                color: {PALETTE['text']};
                selection-background-color: {PALETTE['accent']};
            }}
            QComboBox:focus, QLineEdit:focus {{
                border-color: {PALETTE['accent']};
            }}
            QComboBox QAbstractItemView {{
                background: {PALETTE['panel']};
                border: 1px solid {PALETTE['border']};
                selection-background-color: {PALETTE['accent']};
                color: {PALETTE['text']};
            }}
            #primary_btn {{
                background: {PALETTE['accent']};
                color: #000;
                border: none;
                border-radius: 5px;
                padding: 6px 12px;
                font-weight: 700;
                font-size: 12px;
            }}
            #primary_btn:hover {{ background: #33ecff; }}
            #primary_btn:pressed {{ background: #00b8cc; }}
            #secondary_btn {{
                background: transparent;
                color: {PALETTE['text']};
                border: 1px solid {PALETTE['border']};
                border-radius: 5px;
                padding: 5px 12px;
                font-size: 12px;
            }}
            #secondary_btn:hover {{ border-color: {PALETTE['accent']}; color: {PALETTE['accent']}; }}
            #secondary_btn:checked {{ background: {PALETTE['accent2']}; color: #fff; border-color: {PALETTE['accent2']}; }}
            #status_lbl {{ color: {PALETTE['text_dim']}; font-size: 11px; }}
            #fps_lbl {{ color: {PALETTE['text_dim']}; font-size: 11px; }}
            #plot_frame {{ background: {PALETTE['bg']}; }}
            QScrollBar:vertical {{
                background: {PALETTE['panel']}; width: 6px; border-radius: 3px;
            }}
            QScrollBar::handle:vertical {{
                background: {PALETTE['border']}; border-radius: 3px;
            }}
            QLabel {{ color: {PALETTE['text']}; }}
        """)

    # ── Slots ─────────────────────────────────────────────────────────────
    def _connect(self):
        port = self._port_combo.currentText().strip()
        self._worker.connect(port)

    def _on_status(self, msg, ok):
        self._status_lbl.setText(msg)
        color = PALETTE["green"] if ok else PALETTE["accent2"]
        self._status_lbl.setStyleSheet(f"color:{color};font-size:11px;")

    def _on_data(self, key, value):
        if key not in self._channels:
            return
        ch = self._channels[key]
        ch["data"].append(value)
        ch["strip"].update_value(value, ch["unit"])

    def _refresh_plots(self):
        if self._pause_btn.isChecked():
            return

        # window seconds
        w_text = self._window_combo.currentText().replace(" s", "")
        window_s = float(w_text)
        n_samples = int(window_s / 0.05)   # ~20 Hz sample rate
        n_samples = min(n_samples, HISTORY_LEN)

        for key, ch in self._channels.items():
            data = list(ch["data"])[-n_samples:]
            if not data:
                continue
            x = np.linspace(-len(data) * 0.05, 0, len(data))
            y = np.array(data, dtype=float)
            ch["curve"].setData(x, y)

        # FPS counter
        self._frame_count += 1
        now = time.time()
        elapsed = now - self._last_frame_t
        if elapsed >= 1.0:
            self._fps_lbl.setText(f"fps: {self._frame_count / elapsed:.0f}")
            self._frame_count = 0
            self._last_frame_t = now

    def _add_channel_dialog(self):
        dlg = AddChannelDialog(self._custom_pids, list(self._channels.keys()), self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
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
        # Create plot curve
        pen = pg.mkPen(color=color, width=2)
        curve = self._plot_widget.plot(pen=pen, name=label)

        # Ring buffer
        data = collections.deque(maxlen=HISTORY_LEN)

        # Sidebar strip
        strip = ChannelStrip(key, label, color, unit)
        strip.remove_requested.connect(self._remove_channel)
        # insert before the trailing stretch
        self._strips_layout.insertWidget(self._strips_layout.count() - 1, strip)

        self._channels[key] = {"curve": curve, "data": data, "strip": strip,
                                "color": color, "unit": unit}
        if cmd is not None:
            self._worker.add_channel(key, cmd)

    def _remove_channel(self, key):
        if key not in self._channels:
            return
        ch = self._channels.pop(key)
        self._plot_widget.removeItem(ch["curve"])
        ch["strip"].deleteLater()
        self._worker.remove_channel(key)

    def closeEvent(self, event):
        self._worker.disconnect()
        super().closeEvent(event)


# ── Entry point ──────────────────────────────────────────────────────────────
def main():
    app = QApplication(sys.argv)
    app.setApplicationName("OBD Scope")
    app.setStyle("Fusion")

    # Dark palette base so native widgets inherit dark bg
    pal = QPalette()
    pal.setColor(QPalette.ColorRole.Window,          QColor(PALETTE["bg"]))
    pal.setColor(QPalette.ColorRole.WindowText,      QColor(PALETTE["text"]))
    pal.setColor(QPalette.ColorRole.Base,            QColor(PALETTE["panel"]))
    pal.setColor(QPalette.ColorRole.AlternateBase,   QColor(PALETTE["bg"]))
    pal.setColor(QPalette.ColorRole.Button,          QColor(PALETTE["panel"]))
    pal.setColor(QPalette.ColorRole.ButtonText,      QColor(PALETTE["text"]))
    pal.setColor(QPalette.ColorRole.Highlight,       QColor(PALETTE["accent"]))
    pal.setColor(QPalette.ColorRole.HighlightedText, QColor("#000"))
    app.setPalette(pal)

    win = OBDScope()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()