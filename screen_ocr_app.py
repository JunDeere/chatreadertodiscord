import sys
import time
import re
import os
from collections import deque
from dataclasses import dataclass

import numpy as np
import mss
import easyocr
import requests
from dotenv import load_dotenv

from PySide6.QtCore import Qt, QPoint, QTimer, QObject, QThread, Signal, Slot
from PySide6.QtGui import QPainter, QPen, QColor, QFont
from PySide6.QtWidgets import (
    QApplication,
    QWidget,
    QMainWindow,
    QPushButton,
    QTextEdit,
    QLabel,
    QVBoxLayout,
    QHBoxLayout,
    QSpinBox,
    QMessageBox,
)

# =========================
# CONFIG
# =========================
load_dotenv()

WEBHOOK_URL = os.getenv("WEBHOOK_URL")
RECENT_SENT_LIMIT = int(os.getenv("RECENT_SENT_LIMIT", 10))
MIN_TEXT_LENGTH = int(os.getenv("MIN_TEXT_LENGTH", 4))
SEND_COOLDOWN_SECONDS = float(os.getenv("SEND_COOLDOWN_SECONDS", 1.5))
REQUIRED_STABLE_FRAMES = int(os.getenv("REQUIRED_STABLE_FRAMES", 2))

if not WEBHOOK_URL:
    raise RuntimeError("WEBHOOK_URL is not set in .env")


def normalize_text(text: str) -> str:
    text = text.strip().lower()
    text = re.sub(r"\s+", " ", text)
    return text


def clean_line_for_display(text: str) -> str:
    text = text.strip()
    text = re.sub(r"\s+", " ", text)
    return text


def is_valid_line(text: str) -> bool:
    if not text:
        return False
    if text == "[No text detected]":
        return False
    if len(text.strip()) < MIN_TEXT_LENGTH:
        return False
    return True


def bbox_bottom_y(bbox) -> float:
    # bbox is [[x1,y1],[x2,y2],[x3,y3],[x4,y4]]
    return max(point[1] for point in bbox)


def bbox_left_x(bbox) -> float:
    return min(point[0] for point in bbox)


def pick_bottom_most_line(ocr_results) -> str | None:
    """
    ocr_results item shape from EasyOCR detail=1:
    [bbox, text, confidence]
    """
    candidates = []

    for item in ocr_results:
        if not item or len(item) < 2:
            continue

        bbox = item[0]
        text = clean_line_for_display(item[1])

        if not is_valid_line(text):
            continue

        candidates.append((bbox_bottom_y(bbox), bbox_left_x(bbox), text))

    if not candidates:
        return None

    # Sort by lowest line first; if tied, prefer more-left item
    candidates.sort(key=lambda x: (x[0], -x[1]))
    return candidates[-1][2]


def build_preview_text_from_results(ocr_results) -> str:
    preview_lines = []

    # Sort top-to-bottom for display
    display_items = []
    for item in ocr_results:
        if not item or len(item) < 2:
            continue
        bbox = item[0]
        text = clean_line_for_display(item[1])
        if not is_valid_line(text):
            continue
        top_y = min(point[1] for point in bbox)
        left_x = bbox_left_x(bbox)
        display_items.append((top_y, left_x, text))

    display_items.sort(key=lambda x: (x[0], x[1]))

    for _, _, text in display_items:
        preview_lines.append(text)

    if not preview_lines:
        return "[No text detected]"

    return "\n".join(preview_lines)


def send_to_discord(text: str):
    try:
        response = requests.post(
            WEBHOOK_URL,
            json={"content": text},
            timeout=10
        )
        if response.status_code >= 400:
            print("Discord error:", response.status_code, response.text)
    except Exception as e:
        print("Discord error:", e)


@dataclass
class CaptureRegion:
    left: int = 200
    top: int = 200
    width: int = 500
    height: int = 180


class SelectionOverlay(QWidget):
    def __init__(self, region: CaptureRegion, region_changed_callback):
        super().__init__()
        self.region_changed_callback = region_changed_callback

        self.setWindowTitle("OCR Region")
        self.setWindowFlags(
            Qt.WindowStaysOnTopHint |
            Qt.FramelessWindowHint |
            Qt.Tool
        )
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setGeometry(region.left, region.top, region.width, region.height)

        self._dragging = False
        self._resizing = False
        self.is_adjusting = False
        self._drag_offset = QPoint()
        self._resize_margin = 16
        self._min_w = 120
        self._min_h = 60

    def current_region(self) -> CaptureRegion:
        g = self.geometry()
        return CaptureRegion(g.x(), g.y(), g.width(), g.height())

    def emit_region(self):
        self.region_changed_callback(self.current_region())
        self.update()

    def mousePressEvent(self, event):
        if event.button() != Qt.LeftButton:
            return

        rect = self.rect()
        x = event.position().x()
        y = event.position().y()

        near_right = x >= rect.width() - self._resize_margin
        near_bottom = y >= rect.height() - self._resize_margin

        self.is_adjusting = True

        if near_right or near_bottom:
            self._resizing = True
        else:
            self._dragging = True
            self._drag_offset = event.globalPosition().toPoint() - self.frameGeometry().topLeft()

    def mouseMoveEvent(self, event):
        if self._dragging:
            new_pos = event.globalPosition().toPoint() - self._drag_offset
            self.move(new_pos)
            self.emit_region()
            return

        if self._resizing:
            global_pos = event.globalPosition().toPoint()
            top_left = self.frameGeometry().topLeft()
            new_w = max(self._min_w, global_pos.x() - top_left.x())
            new_h = max(self._min_h, global_pos.y() - top_left.y())
            self.resize(new_w, new_h)
            self.emit_region()
            return

        rect = self.rect()
        x = event.position().x()
        y = event.position().y()
        near_right = x >= rect.width() - self._resize_margin
        near_bottom = y >= rect.height() - self._resize_margin

        if near_right or near_bottom:
            self.setCursor(Qt.SizeFDiagCursor)
        else:
            self.setCursor(Qt.SizeAllCursor)

    def mouseReleaseEvent(self, event):
        self._dragging = False
        self._resizing = False
        self.is_adjusting = False
        self.emit_region()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        painter.setBrush(QColor(0, 255, 0, 30))
        painter.setPen(QPen(QColor(0, 255, 0, 220), 3))
        painter.drawRect(self.rect().adjusted(1, 1, -2, -2))

        g = self.geometry()
        info_text = f"{g.width()} x {g.height()}    x:{g.x()} y:{g.y()}"

        painter.setFont(QFont("Arial", 10, QFont.Bold))
        text_padding_x = 10
        text_padding_y = 8
        text_w = 220
        text_h = 28

        painter.setBrush(QColor(0, 0, 0, 170))
        painter.setPen(QPen(QColor(255, 255, 255, 220), 1))
        painter.drawRoundedRect(8, 8, text_w, text_h, 6, 6)

        painter.setPen(QColor(255, 255, 255))
        painter.drawText(
            8 + text_padding_x,
            8 + text_h - text_padding_y,
            info_text
        )

        painter.setBrush(QColor(255, 255, 255, 230))
        painter.setPen(Qt.NoPen)
        painter.drawRect(self.width() - 14, self.height() - 14, 10, 10)


class OCRWorker(QObject):
    initialized = Signal(bool, str)
    result_ready = Signal(object)   # will emit OCR result list
    status_ready = Signal(str)

    def __init__(self):
        super().__init__()
        self.reader = None
        self.busy = False

    @Slot()
    def initialize(self):
        try:
            self.status_ready.emit("Loading EasyOCR...")
            self.reader = easyocr.Reader(['en'], gpu=False)
            self.initialized.emit(True, "EasyOCR loaded")
        except Exception as e:
            self.initialized.emit(False, f"EasyOCR failed: {e}")

    @Slot(object)
    def process_image(self, img):
        if self.reader is None:
            self.status_ready.emit("EasyOCR not ready")
            return

        if self.busy:
            return

        self.busy = True
        try:
            processed = self.preprocess_image(img)

            # Important: detail=1 and paragraph=False
            results = self.reader.readtext(
                processed,
                detail=1,
                paragraph=False,
                allowlist="abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789!?.,:;'-_()[]{}@#/\\ "
            )

            self.result_ready.emit(results)
        except Exception as e:
            self.status_ready.emit(f"Error: {e}")
        finally:
            self.busy = False

    def preprocess_image(self, img: np.ndarray) -> np.ndarray:
        rgb = img[:, :, :3]
        gray = np.dot(rgb[..., :3], [0.114, 0.587, 0.299]).astype(np.uint8)

        # upscale 3x for better small-text recognition
        gray = np.repeat(np.repeat(gray, 3, axis=0), 3, axis=1)

        # gentler threshold
        gray = np.where(gray > 190, 255, gray).astype(np.uint8)

        return gray


class MainWindow(QMainWindow):
    send_image_for_ocr = Signal(object)

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Screen OCR Reader")
        self.resize(820, 620)

        self.region = CaptureRegion()
        self.overlay = None
        self.ocr_ready = False
        self.capture_in_progress = False

        self.recent_sent = deque(maxlen=RECENT_SENT_LIMIT)
        self.last_sent_at = 0

        self.last_bottom_candidate = ""
        self.bottom_candidate_count = 0
        self.required_stable_frames = REQUIRED_STABLE_FRAMES

        self.ocr_timer = QTimer(self)
        self.ocr_timer.timeout.connect(self.run_capture_tick)

        self.mss_instance = mss.mss()

        self.init_ui()
        self.init_worker()

    def init_ui(self):
        central = QWidget()
        self.setCentralWidget(central)

        self.btn_toggle_box = QPushButton("Show OCR Box")
        self.btn_reset_box = QPushButton("Reset OCR Box")
        self.btn_start = QPushButton("Start Reading")
        self.btn_stop = QPushButton("Stop")
        self.btn_copy = QPushButton("Copy Text")

        self.interval_spin = QSpinBox()
        self.interval_spin.setRange(200, 5000)
        self.interval_spin.setValue(800)
        self.interval_spin.setSuffix(" ms")

        self.status_label = QLabel("Status: Idle")
        self.region_label = QLabel("Region: not set")

        self.text_output = QTextEdit()
        self.text_output.setReadOnly(True)

        controls = QHBoxLayout()
        controls.addWidget(self.btn_toggle_box)
        controls.addWidget(self.btn_reset_box)
        controls.addWidget(self.btn_start)
        controls.addWidget(self.btn_stop)
        controls.addWidget(QLabel("Interval:"))
        controls.addWidget(self.interval_spin)
        controls.addWidget(self.btn_copy)

        layout = QVBoxLayout()
        layout.addLayout(controls)
        layout.addWidget(self.status_label)
        layout.addWidget(self.region_label)
        layout.addWidget(QLabel("Detected Text:"))
        layout.addWidget(self.text_output)

        central.setLayout(layout)

        self.btn_toggle_box.clicked.connect(self.toggle_overlay)
        self.btn_reset_box.clicked.connect(self.reset_overlay)
        self.btn_start.clicked.connect(self.start_reading)
        self.btn_stop.clicked.connect(self.stop_reading)
        self.btn_copy.clicked.connect(self.copy_text)

        self.update_region_label()

    def init_worker(self):
        self.worker_thread = QThread()
        self.worker = OCRWorker()
        self.worker.moveToThread(self.worker_thread)

        self.worker_thread.started.connect(self.worker.initialize)
        self.worker.initialized.connect(self.on_ocr_initialized)
        self.worker.result_ready.connect(self.on_ocr_result)
        self.worker.status_ready.connect(self.update_status)
        self.send_image_for_ocr.connect(self.worker.process_image)

        self.worker_thread.start()

    def on_ocr_initialized(self, ok: bool, message: str):
        self.ocr_ready = ok
        self.update_status(message)
        if not ok:
            QMessageBox.critical(self, "EasyOCR Error", message)

    def create_overlay(self):
        if self.overlay is not None:
            self.overlay.close()
            self.overlay = None

        self.overlay = SelectionOverlay(self.region, self.on_region_changed)
        self.overlay.show()
        self.overlay.raise_()
        self.overlay.activateWindow()
        self.btn_toggle_box.setText("Hide OCR Box")
        self.update_status("OCR box shown")

    def toggle_overlay(self):
        if self.overlay is None:
            self.create_overlay()
            return

        if self.overlay.isVisible():
            self.overlay.hide()
            self.btn_toggle_box.setText("Show OCR Box")
            self.update_status("OCR box hidden")
        else:
            self.overlay.show()
            self.overlay.raise_()
            self.overlay.activateWindow()
            self.btn_toggle_box.setText("Hide OCR Box")
            self.update_status("OCR box shown")

    def reset_overlay(self):
        self.region = CaptureRegion(200, 200, 500, 180)

        if self.overlay is None:
            self.create_overlay()
        else:
            self.overlay.setGeometry(
                self.region.left,
                self.region.top,
                self.region.width,
                self.region.height
            )
            self.overlay.show()
            self.overlay.raise_()
            self.overlay.activateWindow()
            self.overlay.update()
            self.btn_toggle_box.setText("Hide OCR Box")

        self.update_region_label()
        self.update_status("OCR box reset")

    def on_region_changed(self, region: CaptureRegion):
        self.region = region
        self.update_region_label()

    def update_region_label(self):
        self.region_label.setText(
            f"Region: x={self.region.left}, y={self.region.top}, "
            f"w={self.region.width}, h={self.region.height}"
        )

    @Slot(object)
    def on_ocr_result(self, ocr_results):
        preview_text = build_preview_text_from_results(ocr_results)
        self.text_output.setPlainText(preview_text)

        bottom_line = pick_bottom_most_line(ocr_results)

        if not bottom_line:
            self.update_status(f"Reading... {time.strftime('%H:%M:%S')}")
            return

        normalized_bottom = normalize_text(bottom_line)

        if normalized_bottom == self.last_bottom_candidate:
            self.bottom_candidate_count += 1
        else:
            self.last_bottom_candidate = normalized_bottom
            self.bottom_candidate_count = 1

        now = time.time()

        if self.bottom_candidate_count >= self.required_stable_frames:
            if normalized_bottom not in self.recent_sent:
                if now - self.last_sent_at >= SEND_COOLDOWN_SECONDS:
                    send_to_discord(bottom_line)
                    self.recent_sent.append(normalized_bottom)
                    self.last_sent_at = now
                    self.update_status(f"Sent latest bottom line... {time.strftime('%H:%M:%S')}")
                    return

        self.update_status(f"Reading... {time.strftime('%H:%M:%S')}")

    @Slot(str)
    def update_status(self, text: str):
        self.status_label.setText(f"Status: {text}")

    def copy_text(self):
        QApplication.clipboard().setText(self.text_output.toPlainText())
        self.update_status("Copied text to clipboard")

    def start_reading(self):
        if not self.ocr_ready:
            QMessageBox.warning(self, "OCR Not Ready", "EasyOCR is still loading or failed.")
            return

        if self.overlay is None:
            self.create_overlay()

        self.ocr_timer.start(self.interval_spin.value())
        self.update_status("Reading...")

    def stop_reading(self):
        self.ocr_timer.stop()
        self.update_status("Stopped")

    def capture_region(self) -> np.ndarray:
        monitor = {
            "left": self.region.left,
            "top": self.region.top,
            "width": self.region.width,
            "height": self.region.height,
        }

        overlay_was_visible = self.overlay is not None and self.overlay.isVisible()

        if overlay_was_visible:
            self.overlay.hide()
            QApplication.processEvents()
            time.sleep(0.02)

        try:
            shot = self.mss_instance.grab(monitor)
            img = np.array(shot)
        finally:
            if overlay_was_visible and self.overlay is not None:
                self.overlay.show()
                self.overlay.raise_()
                self.overlay.update()
                QApplication.processEvents()

        return img

    def run_capture_tick(self):
        self.ocr_timer.setInterval(self.interval_spin.value())

        if not self.ocr_ready:
            return

        if self.capture_in_progress:
            return

        if self.overlay is None or not self.overlay.isVisible():
            return

        if self.overlay.is_adjusting:
            return

        if self.worker.busy:
            return

        try:
            self.capture_in_progress = True
            img = self.capture_region()
            self.send_image_for_ocr.emit(img)
        finally:
            self.capture_in_progress = False

    def closeEvent(self, event):
        self.ocr_timer.stop()

        if self.overlay is not None:
            self.overlay.close()

        self.worker_thread.quit()
        self.worker_thread.wait()

        self.mss_instance.close()

        super().closeEvent(event)


def main():
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()