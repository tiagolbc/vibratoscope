from __future__ import annotations

import os
import time
import uuid
import queue
import shutil
import logging
import threading
import tempfile

import numpy as np
import psutil
import sounddevice as sd
import soundfile as sf

import matplotlib
matplotlib.use("QtAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QDialog,
    QWidget,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QHBoxLayout,
    QGridLayout,
    QComboBox,
    QLineEdit,
    QCheckBox,
    QFileDialog,
    QMessageBox,
    QSizePolicy,
)


UI_BG = "#09111f"
UI_PANEL = "#0f1b2d"
UI_PANEL_ALT = "#13243a"
UI_PANEL_ALT_2 = "#172a43"
UI_BORDER = "#223858"
UI_TEXT = "#edf4ff"
UI_MUTED = "#93a9cb"
UI_ACCENT = "#38bdf8"
UI_ENTRY_BG = "#0d1726"


class AudioRecorder(QDialog):
    def __init__(self, parent=None, on_save=None):
        super().__init__(parent)
        self.setWindowTitle("Record Audio - Vibrato Scope 2.0")
        self.resize(1180, 760)
        self.setModal(False)
        self.on_save = on_save

        self.recording = False
        self.rec_thread = None
        self.rec_exit_event = None

        self.tmp_file = os.path.join(
            tempfile.gettempdir(),
            f"vibratoscope_recording_{uuid.uuid4().hex}.wav"
        )

        self.sr = 44100
        self.duration = 5.0
        self.chunk = 2048
        self.device_index = None

        self.live_plot = False
        self.plot_mode = "Raw"
        self.db_range = 80
        self.plot_data: list[float] = []

        self.audio_queue: queue.Queue[np.ndarray] = queue.Queue()
        self.recorded_chunks: list[np.ndarray] = []

        self.logger = logging.getLogger(__name__)
        if not self.logger.handlers:
            logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

        self.plot_timer = QTimer(self)
        self.plot_timer.timeout.connect(self.update_plot)

        self.thread_watch_timer = QTimer(self)
        self.thread_watch_timer.setInterval(100)
        self.thread_watch_timer.timeout.connect(self._poll_recorder_thread)
        self._worker_error = None
        self._worker_finished = False
        self._ui_finalized = False
        self._stop_requested_at = None

        self._build_ui()
        self.populate_devices()
        self._apply_theme()
        self.update_axes()
        self.show()

    def _apply_theme(self):
        self.setStyleSheet(f"""
            QWidget {{
                background: {UI_BG};
                color: {UI_TEXT};
                font-family: Calibri, Segoe UI, Arial;
                font-size: 11pt;
            }}
            QDialog {{ background: {UI_BG}; }}
            QLabel#Title {{ font-size: 16pt; font-weight: 700; color: {UI_TEXT}; }}
            QLabel#Muted {{ color: {UI_MUTED}; }}
            QWidget#Card {{
                background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 {UI_PANEL}, stop:1 {UI_PANEL_ALT});
                border: 1px solid {UI_BORDER};
                border-radius: 16px;
            }}
            QLineEdit, QComboBox {{
                background: {UI_ENTRY_BG};
                color: {UI_TEXT};
                border: 1px solid {UI_BORDER};
                border-radius: 10px;
                padding: 7px 10px;
                min-height: 22px;
            }}
            QComboBox QAbstractItemView {{
                background: {UI_ENTRY_BG};
                color: {UI_TEXT};
                selection-background-color: #1d4ed8;
                selection-color: white;
                border: 1px solid {UI_BORDER};
            }}
            QCheckBox {{ color: {UI_TEXT}; spacing: 8px; }}
            QCheckBox::indicator {{ width: 14px; height: 14px; }}
            QCheckBox::indicator:unchecked {{ border: 1px solid {UI_BORDER}; background: {UI_ENTRY_BG}; border-radius: 3px; }}
            QCheckBox::indicator:checked {{ border: 1px solid {UI_ACCENT}; background: {UI_ACCENT}; border-radius: 3px; }}
        """)

        for btn, kind in [
            (self.start_btn, "#10b981"),
            (self.stop_btn, "#ef4444"),
            (self.save_btn, "#334155"),
            (self.cancel_btn, "#334155"),
        ]:
            btn.setCursor(Qt.PointingHandCursor)
            btn.setMinimumHeight(40)
            btn.setStyleSheet(f"""
                QPushButton {{
                    color: white;
                    font-weight: 700;
                    border-radius: 12px;
                    border: 1px solid #93a9cb;
                    padding: 8px 16px;
                    background: {kind};
                }}
                QPushButton:disabled {{ color: #cbd5e1; border: 1px solid #4b5563; background: #334155; }}
            """)

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(18, 16, 18, 16)
        root.setSpacing(12)

        top_card = QWidget()
        top_card.setObjectName("Card")
        top_layout = QVBoxLayout(top_card)
        top_layout.setContentsMargins(18, 16, 18, 16)
        top_layout.setSpacing(12)
        root.addWidget(top_card)

        title = QLabel("Before recording, select the options below.")
        title.setObjectName("Title")
        top_layout.addWidget(title)

        subtitle = QLabel("Increase Max Duration if you want to sing a longer phrase or song")
        subtitle.setObjectName("Muted")
        top_layout.addWidget(subtitle)

        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(10)
        top_layout.addLayout(grid)

        r = 0
        grid.addWidget(self._mini_label("Input Device:"), r, 0)
        self.device_menu = QComboBox()
        self.device_menu.setMinimumWidth(420)
        grid.addWidget(self.device_menu, r, 1, 1, 3)

        grid.addWidget(self._mini_label("Sample Rate (Hz):"), r, 4)
        self.sr_menu = QComboBox()
        self.sr_menu.addItems(["16000", "22050", "44100", "48000"])
        self.sr_menu.setCurrentText("44100")
        grid.addWidget(self.sr_menu, r, 5)
        r += 1

        grid.addWidget(self._mini_label("Buffer Size:"), r, 0)
        self.buffer_menu = QComboBox()
        self.buffer_menu.addItems(["512", "1024", "2048", "4096"])
        self.buffer_menu.setCurrentText("2048")
        grid.addWidget(self.buffer_menu, r, 1)

        grid.addWidget(self._mini_label("Max Duration (s):"), r, 2)
        self.duration_entry = QLineEdit("5")
        self.duration_entry.setMaximumWidth(120)
        grid.addWidget(self.duration_entry, r, 3)

        grid.addWidget(self._mini_label("Plot Mode:"), r, 4)
        self.plot_mode_menu = QComboBox()
        self.plot_mode_menu.addItems(["Raw", "dB"])
        self.plot_mode_menu.currentTextChanged.connect(self.update_plot_mode)
        grid.addWidget(self.plot_mode_menu, r, 5)
        r += 1

        grid.addWidget(self._mini_label("dB Range (±):"), r, 0)
        self.db_range_menu = QComboBox()
        self.db_range_menu.addItems(["60", "80", "100", "120", "140"])
        self.db_range_menu.setCurrentText("80")
        self.db_range_menu.currentTextChanged.connect(self.update_db_range)
        grid.addWidget(self.db_range_menu, r, 1)

        self.live_plot_check = QCheckBox("Enable Live Plotting")
        self.live_plot_check.stateChanged.connect(self.update_live_plot)
        grid.addWidget(self.live_plot_check, r, 2, 1, 2)

        self.status_label = QLabel("Ready")
        self.status_label.setObjectName("Muted")
        grid.addWidget(self.status_label, r, 4, 1, 2, alignment=Qt.AlignRight)

        plot_card = QWidget()
        plot_card.setObjectName("Card")
        plot_layout = QVBoxLayout(plot_card)
        plot_layout.setContentsMargins(14, 14, 14, 14)
        root.addWidget(plot_card, 1)

        self.fig, self.ax = plt.subplots(figsize=(10, 3.2))
        self.fig.patch.set_facecolor(UI_PANEL)
        self.ax.set_facecolor("#030812")
        self.canvas = FigureCanvas(self.fig)
        self.canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.canvas.setMinimumHeight(320)
        plot_layout.addWidget(self.canvas)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(12)
        root.addLayout(btn_row)
        self.start_btn = QPushButton("Record")
        self.start_btn.clicked.connect(self.start_recording)
        btn_row.addWidget(self.start_btn)
        self.stop_btn = QPushButton("Stop")
        self.stop_btn.clicked.connect(self.stop_recording)
        self.stop_btn.setEnabled(False)
        btn_row.addWidget(self.stop_btn)
        self.save_btn = QPushButton("Save")
        self.save_btn.clicked.connect(self.save_recording)
        self.save_btn.setEnabled(False)
        btn_row.addWidget(self.save_btn)
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.clicked.connect(self.close)
        btn_row.addWidget(self.cancel_btn)
        btn_row.addStretch(1)

    def _mini_label(self, text):
        lbl = QLabel(text)
        lbl.setObjectName("Muted")
        return lbl

    def update_plot_mode(self, value=None):
        self.plot_mode = self.plot_mode_menu.currentText()
        self.update_axes()

    def update_db_range(self, value=None):
        try:
            self.db_range = int(self.db_range_menu.currentText())
        except Exception:
            self.db_range = 80
        self.update_axes()

    def update_axes(self):
        self.ax.clear()
        self.fig.patch.set_facecolor(UI_PANEL)
        self.ax.set_facecolor("#030812")
        self.ax.tick_params(colors="#e6f0ff")
        self.ax.xaxis.label.set_color("#f8fbff")
        self.ax.yaxis.label.set_color("#f8fbff")
        for spine in self.ax.spines.values():
            spine.set_color("#2b4d78")
        if self.plot_mode == "Raw":
            self.ax.set_ylim(-32768, 32768)
            self.ax.set_ylabel("Amplitude")
        else:
            self.ax.set_ylim(-self.db_range, self.db_range)
            self.ax.set_ylabel("Amplitude (dB)")
        self.ax.set_xlabel("Time (s)")
        self.canvas.draw_idle()

    def update_live_plot(self, *args):
        self.live_plot = self.live_plot_check.isChecked()
        self.logger.info(f"Live plotting {'enabled' if self.live_plot else 'disabled'}")

    def populate_devices(self):
        try:
            devices = sd.query_devices()
            default_input_index = sd.default.device[0] if sd.default.device else None
            device_names = []
            self.device_indices = []
            seen_names = set()
            for i, dev_info in enumerate(devices):
                if dev_info["max_input_channels"] > 0:
                    name = dev_info["name"]
                    if name not in seen_names:
                        seen_names.add(name)
                        display_name = f"{name} (Index: {i})"
                        device_names.append(display_name)
                        self.device_indices.append(i)
                        if i == default_input_index:
                            try:
                                self.sr = int(dev_info["default_samplerate"])
                                self.sr_menu.setCurrentText(str(self.sr))
                            except Exception:
                                pass
            self.device_menu.clear()
            self.device_menu.addItems(device_names)
            if device_names:
                selected = False
                for i, idx in enumerate(self.device_indices):
                    if idx == default_input_index:
                        self.device_menu.setCurrentIndex(i)
                        self.device_index = idx
                        selected = True
                        break
                if not selected:
                    self.device_menu.setCurrentIndex(0)
                    self.device_index = self.device_indices[0]
            else:
                QMessageBox.warning(self, "Warning", "No active input devices found.")
                self.device_menu.addItem("No devices")
                self.start_btn.setEnabled(False)
        except Exception as e:
            self.logger.error(f"Error loading input devices: {e}")
            QMessageBox.critical(self, "Error", f"Could not load audio devices: {e}")
            self.start_btn.setEnabled(False)

    def start_recording(self):
        if os.path.exists(self.tmp_file):
            try:
                os.remove(self.tmp_file)
            except Exception as e:
                self.logger.error(f"Error removing existing temp file: {e}")

        self.rec_exit_event = threading.Event()
        self._clear_queue()
        self.plot_data = []
        self.recorded_chunks = []

        try:
            self.sr = int(self.sr_menu.currentText())
            self.duration = float(self.duration_entry.text())
            self.chunk = int(self.buffer_menu.currentText())
            self.device_index = self.device_indices[self.device_menu.currentIndex()]
        except (ValueError, IndexError):
            QMessageBox.critical(self, "Error", "Invalid sample rate, duration, buffer size, or device selection.")
            return

        if self.duration <= 0:
            QMessageBox.critical(self, "Error", "Max Duration must be greater than zero.")
            return

        self.ax.clear()
        self.update_axes()
        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.save_btn.setEnabled(False)
        self.status_label.setText("Recording...")

        self.recording = True
        self._worker_error = None
        self._worker_finished = False
        self._ui_finalized = False
        self._stop_requested_at = None
        self.rec_thread = threading.Thread(target=self.recorder, daemon=True, name="VibratoScopeAudioRecorder")
        self.logger.info(
            f"Starting recording: SR={self.sr}, Buffer={self.chunk}, Duration={self.duration}s, "
            f"DeviceIndex={self.device_index}, LivePlot={self.live_plot}, CPU={psutil.cpu_percent()}%"
        )
        self.rec_thread.start()
        self.thread_watch_timer.start()

        if self.live_plot:
            self.plot_timer.start(100)

    def _audio_callback(self, indata, frames, time_info, status):
        if status:
            self.logger.warning(f"Input stream status: {status}")
        try:
            chunk = np.copy(indata[:, 0]).astype(np.int16)
            self.recorded_chunks.append(chunk)
            if self.live_plot:
                try:
                    self.audio_queue.put_nowait(chunk)
                except queue.Full:
                    pass
        except Exception as e:
            self.logger.error(f"Audio callback error: {e}")

    def recorder(self):
        max_frames = int((self.sr / self.chunk) * self.duration)
        frame_count = 0
        start_time = time.time()
        self.logger.info(f"Recorder thread started (target frames={max_frames})")

        try:
            with sd.InputStream(
                samplerate=self.sr,
                blocksize=self.chunk,
                device=self.device_index,
                channels=1,
                dtype="int16",
                callback=self._audio_callback
            ):
                while frame_count < max_frames and not self.rec_exit_event.is_set():
                    time.sleep(self.chunk / self.sr)
                    frame_count += 1
                    if frame_count % 10 == 0:
                        cpu_usage = psutil.cpu_percent()
                        self.logger.info(f"Frame {frame_count}/{max_frames}, CPU={cpu_usage}%")

        except Exception as e:
            self._worker_error = str(e)
            self.logger.exception(f"Failed to record audio: {e}")
            self._worker_finished = True
            return

        elapsed_time = time.time() - start_time
        self.logger.info(f"Recording complete: {frame_count}/{max_frames} frames, {elapsed_time:.2f}s")

        try:
            if self.recorded_chunks:
                audio_data = np.concatenate(self.recorded_chunks).astype(np.int16)
                sf.write(self.tmp_file, audio_data, self.sr, subtype="PCM_16")
                try:
                    size_bytes = os.path.getsize(self.tmp_file)
                except Exception:
                    size_bytes = -1
                self.logger.info(
                    f"Temporary WAV written: path={self.tmp_file}, chunks={len(self.recorded_chunks)}, "
                    f"samples={len(audio_data)}, bytes={size_bytes}"
                )
            else:
                self.logger.error("No audio data captured.")
        except Exception as e:
            self._worker_error = f"Error saving recorded audio: {e}"
            self.logger.exception(self._worker_error)
        finally:
            self._worker_finished = True
            self.logger.info("Recorder thread finished and is waiting for UI finalization")

    def update_plot(self):
        if not self.recording or (self.rec_exit_event and self.rec_exit_event.is_set()):
            self.plot_timer.stop()
            return
        try:
            updated = False
            while not self.audio_queue.empty():
                audio_data = self.audio_queue.get_nowait()
                if self.plot_mode == "dB":
                    # dB is a magnitude measure and must not be multiplied by
                    # waveform polarity.  Display level from -range to 0 dBFS.
                    abs_data = np.abs(audio_data.astype(float)) / 32768.0
                    db_data = 20.0 * np.log10(np.maximum(abs_data, 1e-10))
                    plot_chunk = np.clip(db_data, -self.db_range, 0.0)
                else:
                    plot_chunk = audio_data.astype(float)
                self.plot_data.extend(plot_chunk.tolist())
                updated = True

            if updated and self.plot_data:
                max_samples = int(self.sr // 2) if self.sr else 22050
                if len(self.plot_data) > max_samples:
                    self.plot_data = self.plot_data[-max_samples:]
                time_axis = np.arange(len(self.plot_data), dtype=float) / float(self.sr)
                self.ax.clear()
                self.ax.set_facecolor("#030812")
                self.fig.patch.set_facecolor(UI_PANEL)
                self.ax.tick_params(colors="#e6f0ff")
                self.ax.plot(time_axis, self.plot_data, color="#38bdf8", alpha=0.85, linewidth=1.3)
                self.ax.set_xlabel("Time (s)")
                if self.plot_mode == "Raw":
                    self.ax.set_ylim(-32768, 32768)
                    self.ax.set_ylabel("Amplitude")
                else:
                    self.ax.set_ylim(-self.db_range, 0.0)
                    self.ax.set_ylabel("Level (dBFS)")
                self.ax.xaxis.label.set_color("#f8fbff")
                self.ax.yaxis.label.set_color("#f8fbff")
                for spine in self.ax.spines.values():
                    spine.set_color("#2b4d78")
                self.canvas.draw_idle()
        except Exception as e:
            self.logger.error(f"Error updating plot: {e}")

    def _poll_recorder_thread(self):
        """Main-thread watcher that finalizes UI when the recorder thread ends."""
        if self.rec_thread is None:
            self.thread_watch_timer.stop()
            return

        if self.rec_thread.is_alive():
            if self._stop_requested_at is not None:
                waited = time.time() - self._stop_requested_at
                if waited > 3:
                    self.logger.warning(f"Stop requested {waited:.2f}s ago and recorder thread is still alive")
            return

        if self._ui_finalized:
            self.thread_watch_timer.stop()
            return

        self.thread_watch_timer.stop()
        self.logger.info(
            f"Recorder thread no longer alive. Finalizing UI. worker_finished={self._worker_finished}, "
            f"error={self._worker_error!r}, tmp_exists={os.path.exists(self.tmp_file)}"
        )
        self.after_recording()

    def after_recording(self):
        if self._ui_finalized:
            self.logger.info("after_recording called again; ignoring duplicate finalization")
            return

        self._ui_finalized = True
        self.recording = False
        self.plot_timer.stop()
        self.thread_watch_timer.stop()

        if self.rec_thread is not None and self.rec_thread.is_alive():
            self.logger.warning("after_recording called while recorder thread is still alive; UI finalization postponed")
            self._ui_finalized = False
            self.thread_watch_timer.start()
            return

        self.logger.info(
            f"after_recording: tmp_exists={os.path.exists(self.tmp_file)}, "
            f"chunks={len(self.recorded_chunks)}, queue_empty={self.audio_queue.empty()}"
        )
        self.rec_thread = None

        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)

        if self._worker_error:
            self.status_label.setText("Error")
            QMessageBox.critical(self, "Error", self._worker_error)
            return

        if os.path.exists(self.tmp_file):
            self.save_btn.setEnabled(True)
            self.status_label.setText("Recording complete")
        else:
            self.logger.error("Temporary file missing after recording")
            self.status_label.setText("Failed")
            QMessageBox.critical(self, "Error", "Recording failed: Temporary file was not created.")
            return

        self._plot_final_waveform()

    def _plot_final_waveform(self):
        try:
            audio_data, sr = sf.read(self.tmp_file, dtype="int16")
            if audio_data.ndim > 1:
                audio_data = audio_data[:, 0]
            if self.plot_mode == "dB":
                abs_data = np.abs(audio_data.astype(float)) / 32768.0
                db_data = 20.0 * np.log10(np.maximum(abs_data, 1e-10))
                plot_data = np.clip(db_data, -self.db_range, 0.0)
                y_label = "Level (dBFS)"
                y_lim = (-self.db_range, 0.0)
            else:
                plot_data = audio_data.astype(float)
                y_label = "Amplitude"
                y_lim = (-32768, 32768)
            time_axis = np.arange(len(plot_data), dtype=float) / float(sr)
            self.ax.clear()
            self.fig.patch.set_facecolor(UI_PANEL)
            self.ax.set_facecolor("#030812")
            self.ax.tick_params(colors="#e6f0ff")
            self.ax.plot(time_axis, plot_data, color="#38bdf8", linewidth=1.4)
            self.ax.set_xlabel("Time (s)")
            self.ax.set_ylabel(y_label)
            self.ax.set_ylim(y_lim)
            self.ax.xaxis.label.set_color("#f8fbff")
            self.ax.yaxis.label.set_color("#f8fbff")
            for spine in self.ax.spines.values():
                spine.set_color("#2b4d78")
            self.canvas.draw_idle()
        except Exception as e:
            self.logger.error(f"Error plotting final waveform: {e}")

    def stop_recording(self):
        self.logger.info(
            f"Stop button pressed. recording={self.recording}, rec_thread_alive="
            f"{self.rec_thread.is_alive() if self.rec_thread else False}"
        )
        if self.rec_exit_event:
            self.rec_exit_event.set()
        self._stop_requested_at = time.time()
        self.status_label.setText("Stopping...")
        self.stop_btn.setEnabled(False)
        self.thread_watch_timer.start()

    def save_recording(self):
        save_path, _ = QFileDialog.getSaveFileName(self, "Save Recording", "", "WAV files (*.wav)")
        if save_path:
            try:
                if os.path.exists(save_path):
                    os.remove(save_path)
                shutil.move(self.tmp_file, save_path)
                QMessageBox.information(self, "Saved", f"Recording saved to {save_path}")
                if self.on_save:
                    self.on_save(save_path)
                self.accept()
            except Exception as e:
                self.logger.error(f"Failed to save recording: {e}")
                QMessageBox.critical(self, "Error", f"Failed to save recording: {e}")

    def _clear_queue(self):
        try:
            while not self.audio_queue.empty():
                self.audio_queue.get_nowait()
        except Exception:
            pass

    def closeEvent(self, event):
        try:
            self.logger.info("AudioRecorder closeEvent triggered")
            if self.recording and self.rec_exit_event:
                self.rec_exit_event.set()
            self.plot_timer.stop()
            self.thread_watch_timer.stop()
            self._clear_queue()
            self.plot_data = []
            if self.rec_thread is not None and self.rec_thread.is_alive():
                self.logger.info("Waiting briefly for recorder thread to exit during close")
                self.rec_thread.join(timeout=1.0)
                self.logger.info(f"Recorder thread alive after join? {self.rec_thread.is_alive()}")
            if os.path.exists(self.tmp_file):
                try:
                    os.remove(self.tmp_file)
                except Exception as e:
                    self.logger.error(f"Error removing temp file: {e}")
        except Exception as e:
            self.logger.exception(f"Error during recorder cleanup: {e}")
        super().closeEvent(event)
