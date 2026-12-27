"""AIClean - aplikasi desktop (PySide6 / Qt).

Bukan web app: satu jendela Qt yang memanggil engine yang sama dengan CLI,
lalu menampilkan skor, metrik, temuan dan perbandingan sebelum/sesudah.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QColor, QDragEnterEvent, QDropEvent, QFont
from PySide6.QtWidgets import (
    QAbstractItemView, QApplication, QCheckBox, QComboBox, QFileDialog, QFrame, QGroupBox,
    QHBoxLayout, QHeaderView, QLabel, QLineEdit, QMainWindow, QMessageBox,
    QPlainTextEdit, QProgressBar, QPushButton, QTabWidget, QTableWidget,
    QTableWidgetItem, QTextBrowser, QVBoxLayout, QWidget,
)

from .analyze import analyze_file
from .audio import DEFAULT_FORMAT, FORMATS, output_path
from .repair import repair_file
from .report import LABELS, ORDER, _fmt

APP_NAME = "AIClean"
AUDIO_SUFFIXES = {".mp3", ".wav", ".flac", ".m4a", ".aac", ".ogg", ".opus",
                  ".wma", ".aiff", ".aif", ".mp4", ".wv", ".ape"}
AUDIO_FILTER = (
    "Berkas audio (*.mp3 *.wav *.flac *.m4a *.aac *.ogg *.opus *.wma *.aiff *.aif);;"
    "Semua berkas (*)"
)

COMPARE_KEYS = [
    "effective_bandwidth_hz", "cliff_db_per_khz", "hf_void_db", "hf_shelf_db",
    "noise_floor_dbfs", "digital_silence_ratio", "stereo_correlation",
    "hf_dynamics_db", "hf_tracking_db", "peak_dbfs", "true_peak_dbtp", "lufs_i",
    "rms_dbfs", "crest_db",
]

ORIGIN_ID = {
    "generator": "Pola generatif",
    "codec": "Codec",
    "mastering": "Mastering",
}

VERDICT_COLOR = {
    "bersih": "#3ecf8e",
    "ringan": "#6fbf5f",
    "sedang": "#f2c744",
    "kuat": "#f2685a",
}

STYLE = """
QWidget { background: #14161a; color: #e6e8ec; font-size: 13px; }
QFrame#card { background: #1b1e24; border: 1px solid #2a2f38; border-radius: 10px; }
QLabel#title { font-size: 21px; font-weight: 700; }
QLabel#sub { color: #9aa3b0; }
QLabel#big { font-size: 38px; font-weight: 700; }
QLabel#cap { color: #9aa3b0; font-size: 11px; }
QPushButton { background: #232833; border: 1px solid #333a46; border-radius: 8px; padding: 8px 14px; }
QPushButton:hover { background: #2b3140; }
QPushButton:disabled { color: #5c636e; background: #191c21; border-color: #23272e; }
QPushButton#primary { background: #2f6fdb; border-color: #2f6fdb; color: #ffffff; font-weight: 600; }
QPushButton#primary:hover { background: #3a7dee; }
QPushButton#primary:disabled { background: #23303f; border-color: #23303f; color: #6a768a; }
QLineEdit { background: #14161a; border: 1px solid #2a2f38; border-radius: 8px; padding: 8px; }
QTableWidget { background: #1b1e24; border: 1px solid #2a2f38; gridline-color: #262b34;
               selection-background-color: #2a3444; }
QHeaderView::section { background: #21262f; border: 0; padding: 6px; color: #9aa3b0; }
QTabWidget::pane { border: 1px solid #2a2f38; border-radius: 8px; top: -1px; }
QTabBar::tab { padding: 8px 16px; color: #9aa3b0; background: transparent; }
QTabBar::tab:selected { color: #e6e8ec; border-bottom: 2px solid #2f6fdb; }
QPlainTextEdit, QTextBrowser { background: #101216; border: 1px solid #2a2f38;
                               border-radius: 8px; color: #c9d1d9; }
QProgressBar { background: #21262f; border: 0; border-radius: 5px; height: 8px; }
QProgressBar::chunk { background: #2f6fdb; border-radius: 5px; }
QStatusBar { color: #9aa3b0; }
QGroupBox { border: 1px solid #2a2f38; border-radius: 10px; margin-top: 9px;
            padding: 12px 12px 8px 12px; background: #1b1e24; }
QGroupBox::title { subcontrol-origin: margin; left: 14px; padding: 0 6px;
                   color: #9aa3b0; font-size: 11px; }
QCheckBox { color: #e6e8ec; spacing: 7px; }
QCheckBox::indicator { width: 15px; height: 15px; border-radius: 4px;
                       border: 1px solid #3a424f; background: #14161a; }
QCheckBox::indicator:checked { background: #2f6fdb; border-color: #2f6fdb; }
QScrollBar:vertical { background: #14161a; width: 10px; }
QScrollBar::handle:vertical { background: #2f3540; border-radius: 4px; min-height: 24px; }
"""


# --------------------------------------------------------------------------- #
# workers
# --------------------------------------------------------------------------- #
class AnalyzeWorker(QThread):
    done = Signal(object)
    failed = Signal(str)

    def __init__(self, path: str, parent=None):
        super().__init__(parent)
        self.path = path

    def run(self) -> None:
        try:
            self.done.emit(analyze_file(self.path))
        except Exception as exc:  # surfaced to the user, not swallowed
            self.failed.emit(f"{type(exc).__name__}: {exc}")


class RepairWorker(QThread):
    done = Signal(object)
    failed = Signal(str)

    def __init__(self, src: str, dst: str, opts: dict | None = None, parent=None):
        super().__init__(parent)
        self.src, self.dst = src, dst
        self.opts = opts or {}

    def run(self) -> None:
        try:
            self.done.emit(repair_file(self.src, self.dst, **self.opts))
        except Exception as exc:  # surfaced to the user, not swallowed
            self.failed.emit(f"{type(exc).__name__}: {exc}")


# --------------------------------------------------------------------------- #
# small widgets
# --------------------------------------------------------------------------- #
class ScoreCard(QFrame):
    def __init__(self, title: str, hint: str, parent=None):
        super().__init__(parent)
        self.setObjectName("card")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(18, 14, 18, 16)
        lay.setSpacing(4)
        cap = QLabel(title.upper())
        cap.setObjectName("cap")
        self.value = QLabel("—")
        self.value.setObjectName("big")
        self.bar = QProgressBar()
        self.bar.setRange(0, 100)
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(8)
        self.hint = QLabel(hint)
        self.hint.setObjectName("sub")
        self.hint.setWordWrap(True)
        lay.addWidget(cap)
        lay.addWidget(self.value)
        lay.addWidget(self.bar)
        lay.addWidget(self.hint)

    def set_score(self, score: float | None, verdict: str = "") -> None:
        if score is None:
            self.value.setText("—")
            self.value.setStyleSheet("")
            self.bar.setValue(0)
            return
        color = VERDICT_COLOR.get(verdict, "#4f9cf9")
        self.value.setText(f"{score:.1f}")
        self.value.setStyleSheet(f"color: {color};")
        self.bar.setValue(int(round(score)))
        self.bar.setStyleSheet(f"QProgressBar::chunk {{ background: {color}; border-radius: 5px; }}")


def _table() -> QTableWidget:
    t = QTableWidget(0, 2)
    t.verticalHeader().setVisible(False)
    t.setEditTriggers(QAbstractItemView.NoEditTriggers)
    t.setSelectionBehavior(QAbstractItemView.SelectRows)
    t.setAlternatingRowColors(False)
    t.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
    t.horizontalHeader().setStretchLastSection(True)
    return t


# --------------------------------------------------------------------------- #
# main window
# --------------------------------------------------------------------------- #
class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle(f"{APP_NAME} — pembersih artefak permukaan audio")
        self.resize(1120, 820)
        self.setMinimumSize(900, 640)
        self.setAcceptDrops(True)
        self.src: Path | None = None
        self.analysis: dict | None = None
        self.repair: dict | None = None
        self.output: Path | None = None
        self.worker: QThread | None = None
        self._build()
        self.setStyleSheet(STYLE)
        self.statusBar().showMessage("Pilih berkas audio untuk mulai.")
        self._refresh_buttons()

    # -- layout ------------------------------------------------------------ #
    def _build(self) -> None:
        root = QWidget()
        self.setCentralWidget(root)
        lay = QVBoxLayout(root)
        lay.setContentsMargins(20, 18, 20, 14)
        lay.setSpacing(14)

        head = QHBoxLayout()
        titles = QVBoxLayout()
        t = QLabel(APP_NAME)
        t.setObjectName("title")
        s = QLabel("Mengukur dan merapikan artefak permukaan audio — "
                   "sepenuhnya offline, di komputer ini.")
        s.setObjectName("sub")
        titles.addWidget(t)
        titles.addWidget(s)
        head.addLayout(titles)
        head.addStretch(1)
        lay.addLayout(head)

        file_card = QFrame()
        file_card.setObjectName("card")
        fl = QHBoxLayout(file_card)
        fl.setContentsMargins(16, 12, 16, 12)
        fl.setSpacing(10)
        self.path_edit = QLineEdit()
        self.path_edit.setReadOnly(True)
        self.path_edit.setPlaceholderText("Belum ada berkas — klik Pilih atau tarik berkas ke sini")
        self.btn_pick = QPushButton("Pilih berkas…")
        self.btn_pick.clicked.connect(self.choose_file)
        self.btn_analyze = QPushButton("Analisis")
        self.btn_analyze.clicked.connect(self.start_analysis)
        self.btn_repair = QPushButton("Bersihkan")
        self.btn_repair.setObjectName("primary")
        self.btn_repair.clicked.connect(self.start_repair)
        fl.addWidget(self.path_edit, 1)
        fl.addWidget(self.btn_pick)
        fl.addWidget(self.btn_analyze)
        fl.addWidget(self.btn_repair)
        lay.addWidget(file_card)

        scores = QHBoxLayout()
        scores.setSpacing(14)
        self.card_total = ScoreCard("Skor artefak permukaan",
                                    "Semua artefak yang terukur, termasuk kerusakan codec.")
        self.card_gen = ScoreCard("Artefak pola generatif (indikatif)",
                                  "Subset temuan permukaan yang sering muncul pada "
                                  "keluaran model generatif; petunjuk saja, bukan "
                                  "klasifikasi asal-usul.")
        scores.addWidget(self.card_total)
        scores.addWidget(self.card_gen)
        lay.addLayout(scores)

        # Same wording as the README: a verdict summarises measured surface
        # artifacts. It does not say who or what made the audio.
        self.warn = QLabel("Verdict dan kedua skor = ringkasan artefak permukaan yang "
                           "terukur, bukan bukti audio dibuat manusia atau AI. Skor 0,0 "
                           "tidak menjamin lolos detektor pihak lain.")
        self.warn.setObjectName("sub")
        self.warn.setWordWrap(True)
        lay.addWidget(self.warn)

        group = QGroupBox("PEMROSESAN")
        gl = QHBoxLayout(group)
        gl.setContentsMargins(6, 4, 6, 4)
        gl.setSpacing(16)
        self.checks: dict[str, QCheckBox] = {}
        for key, label, tip in (
            ("spectral", "Spectral", "Spectral Artifact Removal — notch nada watermark, "
                                   "isi HF sintetis hanya untuk lowpass berat, "
                                   "kembalikan tekstur HF."),
            ("temporal", "Temporal", "Temporal Pattern Normalization — micro-warp "
                                   "±3,5 ms untuk memecah grid onset yang terlalu presisi."),
            ("dynamic", "Dynamic", "Dynamic Range Processing — ekspansi mikro-dinamis "
                                  "agar envelope mengikuti dinamika natural."),
            ("stereo", "Stereo", "Stereo Field Correction — polaritas, balance, "
                                 "mono-kan LF, dan lebar stereo."),
            ("phase", "Fase", "Phase Decorrelation — rantai all-pass dengan LFO "
                                "lambat; fase antar-frekuensi bergeser tanpa ubah "
                                "magnitudo atau keseimbangan tonal."),
            ("warp", "Warp", "Micro Time Warp — resampling halus kurva sinus 8–12 s, "
                               "kecepatan putar ±0,15–0,3%; blok frame watermark "
                               "kehilangan sinkronisasi tanpa terdengar fals."),
            ("resample", "Resample", "Sample-Rate Cycle — resampling 44,1→48→40→44,1 kHz "
                                     "(tahap 40 kHz dilewati bila akan memotong pita sumber) "
                                     "dengan dither TPDF di tiap tahap antara untuk "
                                     "menghapus sisa kuantisasi tokenizer audio AI."),
            ("metadata", "Metadata", "Metadata Sanitization — hapus tag, encoder, "
                                     "Xing dan metadata generasi."),
            ("quality_guard", "Quality gate", "Batalkan tahap yang menurunkan "
                                              "bandwidth atau menggeser keseimbangan "
                                              "tonal di luar anggaran."),
        ):
            cb = QCheckBox(label)
            cb.setChecked(True)
            cb.setToolTip(tip)
            self.checks[key] = cb
            gl.addWidget(cb)
        gl.addStretch(1)
        lay.addWidget(group)

        fmt_group = QGroupBox("FORMAT KELUARAN")
        fl2 = QHBoxLayout(fmt_group)
        fl2.setContentsMargins(6, 4, 6, 4)
        fl2.setSpacing(12)
        self.format_combo = QComboBox()
        for key in FORMATS:
            self.format_combo.addItem(FORMATS[key]["label"], key)
        default_idx = self.format_combo.findData(DEFAULT_FORMAT)
        if default_idx >= 0:
            self.format_combo.setCurrentIndex(default_idx)
        self.format_combo.setToolTip(
            "mp3 (default) = CBR 320 kb/s, 44,1 kHz, stereo; "
            "wav24 dan wav16 tetap tersedia untuk master lossless.")
        fmt_hint = QLabel("Metadata selalu dikosongkan.")
        fmt_hint.setObjectName("sub")
        self.hf_combo = QComboBox()
        for key, label in (("hybrid", "HF: hybrid (SBR + waveshape)"),
                           ("sbr", "HF: SBR fase-terkunci"),
                           ("waveshape", "HF: waveshaping")):
            self.hf_combo.addItem(label, key)
        self.hf_combo.setToolTip(
            "Cara mengisi kembali HF pada lowpass berat. Hybrid memakai harmonik "
            "fase-terkunci plus waveshaping; SBR saja paling netral; waveshape "
            "adalah cara lama.")
        self.preset_combo = QComboBox()
        for key, label in (("quality", "Preset: kualitas"),
                           ("undetected", "Preset: undetected")):
            self.preset_combo.addItem(label, key)
        self.preset_combo.setToolTip(
            "undetected menambah pitch -6 sen, room tone di awal/ekor, hop AAC, "
            "dan tag minimal. Kualitas tetap dijaga quality gate.")
        fl2.addWidget(self.format_combo)
        fl2.addWidget(self.hf_combo)
        fl2.addWidget(self.preset_combo)
        fl2.addWidget(fmt_hint)
        fl2.addStretch(1)
        lay.addWidget(fmt_group)

        self.tabs = QTabWidget()

        findings_page = QWidget()
        fpl = QVBoxLayout(findings_page)
        fpl.setContentsMargins(12, 12, 12, 12)
        fpl.setSpacing(8)
        self.findings_table = QTableWidget(0, 3)
        self.findings_table.setHorizontalHeaderLabels(["Asal", "Temuan", "Bobot"])
        self.findings_table.verticalHeader().setVisible(False)
        self.findings_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.findings_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.findings_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.findings_table.horizontalHeader().setStretchLastSection(True)
        self.findings_table.itemSelectionChanged.connect(self._show_detail)
        self.detail = QTextBrowser()
        self.detail.setMinimumHeight(90)
        self.detail.setMaximumHeight(150)
        fpl.addWidget(self.findings_table, 3)
        fpl.addWidget(self.detail, 1)
        self.tabs.addTab(findings_page, "Temuan")

        self.metrics_table = _table()
        self.tabs.addTab(self.metrics_table, "Metrik")

        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setFont(QFont("Consolas" if sys.platform == "win32" else "monospace", 9))
        self.tabs.addTab(self.log, "Log")

        lay.addWidget(self.tabs, 1)

        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setFixedHeight(6)
        self.progress.setVisible(False)
        lay.addWidget(self.progress)

    # -- helpers ------------------------------------------------------------ #
    def _busy(self, on: bool, message: str = "") -> None:
        self.progress.setVisible(on)
        self.btn_pick.setEnabled(not on)
        self._refresh_buttons()
        if message:
            self.statusBar().showMessage(message)

    def _refresh_buttons(self) -> None:
        busy = self.worker is not None
        self.btn_analyze.setEnabled(self.src is not None and not busy)
        self.btn_repair.setEnabled(self.src is not None and self.analysis is not None and not busy)

    def log_line(self, text: str) -> None:
        self.log.appendPlainText(text)

    def feature_opts(self) -> dict:
        return {key: cb.isChecked() for key, cb in self.checks.items()}

    def output_format(self) -> str:
        return str(self.format_combo.currentData())

    # -- file handling ------------------------------------------------------ #
    def choose_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Pilih berkas audio", "", AUDIO_FILTER)
        if path:
            self.set_source(path)

    def set_source(self, path: str | Path) -> None:
        p = Path(path)
        if not p.is_file():
            QMessageBox.warning(self, APP_NAME, f"Berkas tidak ditemukan:\n{p}")
            return
        self.src = p
        self.analysis = None
        self.repair = None
        self.output = None
        self.path_edit.setText(str(p))
        self.card_total.set_score(None)
        self.card_gen.set_score(None)
        self.findings_table.setRowCount(0)
        self.metrics_table.setRowCount(0)
        self.metrics_table.setColumnCount(2)
        self.metrics_table.setHorizontalHeaderLabels(["Metrik", "Nilai"])
        self.detail.clear()
        self.log.clear()
        self.log_line(f"Berkas: {p}  ({p.stat().st_size / 1e6:.1f} MB)")
        self.statusBar().showMessage("Siap dianalisis.")
        self._refresh_buttons()

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            for url in event.mimeData().urls():
                if Path(url.toLocalFile()).suffix.lower() in AUDIO_SUFFIXES:
                    event.acceptProposedAction()
                    return
        event.ignore()

    def dropEvent(self, event: QDropEvent) -> None:
        for url in event.mimeData().urls():
            p = Path(url.toLocalFile())
            if p.suffix.lower() in AUDIO_SUFFIXES:
                self.set_source(p)
                event.acceptProposedAction()
                return
        event.ignore()

    # -- analyze ------------------------------------------------------------ #
    def start_analysis(self) -> None:
        if not self.src or self.worker is not None:
            return
        self.worker = AnalyzeWorker(str(self.src), self)
        self.worker.done.connect(self._on_analyze_done)
        self.worker.failed.connect(self._on_failed)
        self.worker.finished.connect(self._on_worker_finished)
        self._busy(True, "Menganalisis… membaca seluruh berkas.")
        self.tabs.setCurrentIndex(0)
        self.log_line("— analisis dimulai —")
        self.worker.start()

    def _on_analyze_done(self, result: object) -> None:
        self._apply_analysis(result)  # type: ignore[arg-type]

    def _apply_analysis(self, result: dict) -> None:
        self.analysis = result
        self.card_total.set_score(result["score"], result["verdict"])
        self.card_gen.set_score(result["generator_score"], result["generator_verdict"])
        self._fill_findings(result["findings"])
        self._fill_metrics(result["metrics"])
        m = result["metrics"]
        self.log_line(
            f"  bandwidth {m['effective_bandwidth_hz']:.0f} Hz · "
            f"peak {m['peak_dbfs']:+.2f} dBFS · "
            f"RMS {m['rms_dbfs']:.2f} dBFS · {m['duration_s']:.1f} s"
        )
        self.log_line(
            f"  artefak permukaan {result['score']:.1f} ({result['verdict']}), "
            f"artefak pola generatif (indikatif) {result['generator_score']:.1f} "
            f"({result['generator_verdict']})"
        )
        self.log_line(f"  {len(result['findings'])} temuan")
        self.statusBar().showMessage(
            f"Selesai: artefak permukaan {result['score']:.1f} · "
            f"pola generatif (indikatif) {result['generator_score']:.1f}"
        )

    def _fill_findings(self, findings: list[dict]) -> None:
        self.findings_table.setRowCount(len(findings))
        self.findings_table.setHorizontalHeaderLabels(["Asal", "Temuan", "Bobot"])
        for row, f in enumerate(findings):
            origin = ORIGIN_ID.get(f["origin"], f["origin"])
            cells = [origin, f["label"], f"{f['severity'] * f['weight']:.2f}"]
            for col, text in enumerate(cells):
                item = QTableWidgetItem(text)
                if col == 0:
                    item.setForeground(QColor("#f2685a" if f["origin"] == "generator" else "#9aa3b0"))
                item.setData(Qt.UserRole, f["detail"])
                self.findings_table.setItem(row, col, item)
        self.detail.clear()
        if findings:
            self.findings_table.selectRow(0)
            self._show_detail()

    def _show_detail(self) -> None:
        rows = self.findings_table.selectionModel().selectedRows()
        if not rows:
            return
        item = self.findings_table.item(rows[0].row(), 0)
        if item is not None:
            self.detail.setPlainText(str(item.data(Qt.UserRole) or ""))

    def _fill_metrics(self, metrics: dict) -> None:
        keys = [k for k in ORDER if k in metrics]
        self.metrics_table.setColumnCount(2)
        self.metrics_table.setHorizontalHeaderLabels(["Metrik", "Nilai"])
        self.metrics_table.setRowCount(len(keys))
        for row, key in enumerate(keys):
            self.metrics_table.setItem(row, 0, QTableWidgetItem(LABELS.get(key, key)))
            self.metrics_table.setItem(row, 1, QTableWidgetItem(_fmt(key, metrics[key])))

    # -- repair ------------------------------------------------------------- #
    def start_repair(self) -> None:
        if not self.src or self.analysis is None or self.worker is not None:
            return
        key = self.output_format()
        fmt = FORMATS[key]
        default = output_path(self.src, None, fmt["ext"])
        path, _ = QFileDialog.getSaveFileName(
            self, "Simpan hasil bersih sebagai", default,
            f"{fmt['label']} (*{fmt['ext']})",
        )
        if not path:
            return
        self.output = Path(path)
        opts = self.feature_opts()
        active = [k for k, v in opts.items() if v]
        opts["out_format"] = key
        opts["hf_method"] = self.hf_combo.currentData()
        opts["preset"] = self.preset_combo.currentData()
        self.log_line("  processor aktif: " + (", ".join(active) if active else "tidak ada"))
        self.worker = RepairWorker(str(self.src), str(self.output), opts, self)
        self.worker.done.connect(self._on_repair_done)
        self.worker.failed.connect(self._on_failed)
        self.worker.finished.connect(self._on_worker_finished)
        self._busy(True, "Membersihkan… menjalankan rantai perbaikan dan mengukur ulang.")
        self.log_line(f"— perbaikan dimulai, keluaran: {self.output} —")
        self.worker.start()

    def _on_repair_done(self, result: object) -> None:
        self._apply_repair(result)  # type: ignore[arg-type]

    def _apply_repair(self, result: dict) -> None:
        self.repair = result
        self.output = Path(result["output"])
        after = result["after"]
        self.card_total.set_score(after["score"], after["verdict"])
        self.card_gen.set_score(after["generator_score"], after["generator_verdict"])
        self._fill_findings(after["findings"])
        self._fill_comparison(result)
        self.tabs.setCurrentIndex(1)
        for act in result["actions"]:
            self.log_line(f"  · {act['step']}: {act['detail']}")
        self.log_line(
            f"  artefak permukaan {result['before']['score']:.1f} → {after['score']:.1f} · "
            f"pola generatif (indikatif) {result['before']['generator_score']:.1f} → "
            f"{after['generator_score']:.1f}"
        )
        q = result.get("quality")
        if q:
            self.log_line(
                f"  kualitas vs sumber: deviasi band maks {q['band_deviation_max_db']:.2f} dB "
                f"(anggaran {q['tonal_budget_db']:.1f}), berbobot "
                f"{q['band_deviation_weighted_db']:.2f} dB, delta loudness "
                f"{(q['lufs_delta'] if q['lufs_delta'] is not None else 0.0):+.2f} LU, bandwidth "
                f"{q['bandwidth_source_hz']:.0f} → {q['bandwidth_output_hz']:.0f} Hz"
            )
        self.statusBar().showMessage(f"Bersih. Disimpan ke {result['output']}")
        self._ask_open_folder()

    def _fill_comparison(self, result: dict) -> None:
        before, after = result["before"]["metrics"], result["after"]["metrics"]
        keys = [k for k in COMPARE_KEYS if k in before and k in after]
        t = self.metrics_table
        t.setColumnCount(4)
        t.setHorizontalHeaderLabels(["Metrik", "Sebelum", "Sesudah", "Δ"])
        t.setRowCount(len(keys))
        for row, key in enumerate(keys):
            bv, av = before[key], after[key]
            if bv is None or av is None:
                continue
            if key == "digital_silence_ratio":
                b_s, a_s, d_s = f"{bv * 100:.3f} %", f"{av * 100:.3f} %", f"{(av - bv) * 100:+.3f} %"
            else:
                b_s, a_s, d_s = f"{bv:,.2f}", f"{av:,.2f}", f"{av - bv:+,.2f}"
            t.setItem(row, 0, QTableWidgetItem(LABELS.get(key, key)))
            t.setItem(row, 1, QTableWidgetItem(b_s))
            t.setItem(row, 2, QTableWidgetItem(a_s))
            delta = QTableWidgetItem(d_s)
            delta.setForeground(QColor("#3ecf8e" if self._better(key, av - bv) else "#f2685a"))
            t.setItem(row, 3, delta)

    @staticmethod
    def _better(key: str, delta: float) -> bool:
        if key in {"effective_bandwidth_hz", "stereo_correlation", "hf_dynamics_db",
                   "hf_tracking_db", "crest_db", "lufs_i"}:
            return delta >= 0
        return delta <= 0

    def _ask_open_folder(self) -> None:
        if not self.output:
            return
        box = QMessageBox(self)
        box.setWindowTitle(APP_NAME)
        box.setText("Berkas bersih sudah disimpan.")
        box.setInformativeText(str(self.output))
        open_btn = box.addButton("Buka folder", QMessageBox.AcceptRole)
        box.addButton("Tutup", QMessageBox.RejectRole)
        box.exec()
        if box.clickedButton() is open_btn:
            self.open_folder()

    def open_folder(self) -> None:
        target = self.output or self.src
        if not target:
            return
        folder = str(Path(target).parent)
        try:
            if sys.platform == "win32":
                os.startfile(folder)  # type: ignore[attr-defined]
            elif sys.platform == "darwin":
                subprocess.Popen(["open", folder])
            else:
                subprocess.Popen(["xdg-open", folder])
        except Exception as exc:
            self.log_line(f"  tidak bisa membuka folder: {exc}")

    # -- worker lifecycle --------------------------------------------------- #
    def _on_failed(self, message: str) -> None:
        self.log_line(f"  GAGAL: {message}")
        QMessageBox.critical(self, APP_NAME, f"Gagal memproses berkas:\n\n{message}")

    def _on_worker_finished(self) -> None:
        self.worker = None
        self._busy(False)

    def closeEvent(self, event) -> None:  # noqa: N802 (Qt naming)
        if self.worker is not None and self.worker.isRunning():
            self.worker.wait(4000)
        super().closeEvent(event)


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv if argv is None else argv)
    app = QApplication(args)
    app.setApplicationName(APP_NAME)
    app.setApplicationDisplayName(APP_NAME)
    win = MainWindow()
    if len(args) > 1 and Path(args[1]).is_file():
        win.set_source(args[1])
    win.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
