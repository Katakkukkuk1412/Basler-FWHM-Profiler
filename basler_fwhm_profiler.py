import sys
import csv
import time
import faulthandler
import numpy as np
from scipy.optimize import curve_fit
from scipy.ndimage import map_coordinates, gaussian_filter
from PyQt6 import QtWidgets, QtCore
import pyqtgraph as pg

faulthandler.enable()

try:
    from pypylon import pylon
    HAS_PYPYLON = True
except ImportError:
    HAS_PYPYLON = False

pg.setConfigOptions(imageAxisOrder="row-major", antialias=True)

FWHM_FACTOR = 2.0 * np.sqrt(2.0 * np.log(2.0))  # ~2.35482


def gaussian_1d(x, y0, amp, mu, sigma):
    return y0 + amp * np.exp(-0.5 * ((x - mu) / sigma) ** 2)


def fit_gaussian_profile(x, y):
    """Perform 1D Gaussian fitting and return (params, y_fit, fwhm_px, r2)."""
    if len(x) < 5 or np.ptp(y) < 3.0:
        return None

    y0_init = float(np.percentile(y, 10))
    amp_init = float(np.max(y) - y0_init)
    mu_init = float(x[np.argmax(y)])

    half_max = y0_init + 0.5 * amp_init
    above = x[y >= half_max]
    if len(above) >= 2 and (above[-1] - above[0]) > 0:
        sigma_init = max(float(above[-1] - above[0]) / FWHM_FACTOR, 0.5)
    else:
        sigma_init = max(float(x[-1] - x[0]) * 0.1, 1.0)

    span = max(float(x[-1] - x[0]), 1.0)
    bounds = (
        [-np.inf, 0.0, float(x.min()), 0.2],
        [np.inf, np.inf, float(x.max()), span],
    )

    try:
        popt, _ = curve_fit(
            gaussian_1d,
            x,
            y,
            p0=[y0_init, amp_init, mu_init, sigma_init],
            bounds=bounds,
            maxfev=800,
        )
        y_fit = gaussian_1d(x, *popt)
        ss_res = float(np.sum((y - y_fit) ** 2))
        ss_tot = float(np.sum((y - np.mean(y)) ** 2))
        r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0
        fwhm_px = FWHM_FACTOR * float(popt[3])
        return popt, y_fit, fwhm_px, r2
    except Exception:
        return None


class BaslerFWHMProfiler(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Basler Real-Time Line Profile & Gaussian FWHM")
        self.resize(1380, 820)

        self.camera = None
        self.converter = None
        self.demo_mode = False
        self.roi_initialized = False
        self.last_frame_shape = (3648, 5472)
        self.frame_count = 0
        self.last_profile_data = None
        self.pixel_pitch_um = 2.40  # Basler acA5472-17um pixel size

        self._init_ui()
        self._connect_camera()

        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self._update_frame)
        self.timer.start(30)

    def _init_ui(self):
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        main_layout = QtWidgets.QHBoxLayout(central)

        # ---------- Left Panel: Camera Feed & Controls ----------
        left_panel = QtWidgets.QVBoxLayout()
        main_layout.addLayout(left_panel, stretch=3)

        ctrl_bar = QtWidgets.QHBoxLayout()
        left_panel.addLayout(ctrl_bar)

        self.status_label = QtWidgets.QLabel("Status: Initializing...")
        self.status_label.setStyleSheet("font-weight: bold; color: #00aa00;")
        ctrl_bar.addWidget(self.status_label)

        btn_reconnect = QtWidgets.QPushButton("Reconnect")
        btn_reconnect.clicked.connect(self._connect_camera)
        ctrl_bar.addWidget(btn_reconnect)
        ctrl_bar.addStretch()

        ctrl_bar.addWidget(QtWidgets.QLabel("Exposure (µs):"))
        self.exp_spin = QtWidgets.QDoubleSpinBox()
        self.exp_spin.setRange(20, 500000)
        self.exp_spin.setSingleStep(100)
        self.exp_spin.setValue(1000.0)
        self.exp_spin.valueChanged.connect(self._set_exposure)
        ctrl_bar.addWidget(self.exp_spin)

        ctrl_bar.addWidget(QtWidgets.QLabel("Gain (dB):"))
        self.gain_spin = QtWidgets.QDoubleSpinBox()
        self.gain_spin.setRange(0.0, 24.0)
        self.gain_spin.setSingleStep(1.0)
        self.gain_spin.setDecimals(1)
        self.gain_spin.setValue(0.0)
        self.gain_spin.valueChanged.connect(self._set_gain)
        ctrl_bar.addWidget(self.gain_spin)

        ctrl_bar.addWidget(QtWidgets.QLabel("Pixel Size (µm):"))
        self.pitch_spin = QtWidgets.QDoubleSpinBox()
        self.pitch_spin.setRange(0.1, 50.0)
        self.pitch_spin.setDecimals(2)
        self.pitch_spin.setValue(self.pixel_pitch_um)
        self.pitch_spin.valueChanged.connect(self._set_pixel_pitch)
        ctrl_bar.addWidget(self.pitch_spin)

        roi_bar = QtWidgets.QHBoxLayout()
        left_panel.addLayout(roi_bar)

        self.auto_track_cb = QtWidgets.QCheckBox("Auto-Track Peak")
        roi_bar.addWidget(self.auto_track_cb)

        self.auto_contrast_cb = QtWidgets.QCheckBox("Auto Contrast (Display)")
        self.auto_contrast_cb.setChecked(True)
        roi_bar.addWidget(self.auto_contrast_cb)

        btn_h = QtWidgets.QPushButton("Horizontal (H)")
        btn_h.clicked.connect(lambda: self._reset_line("H"))
        roi_bar.addWidget(btn_h)

        btn_v = QtWidgets.QPushButton("Vertical (V)")
        btn_v.clicked.connect(lambda: self._reset_line("V"))
        roi_bar.addWidget(btn_v)

        btn_view = QtWidgets.QPushButton("Reset View")
        btn_view.clicked.connect(self._reset_view)
        roi_bar.addWidget(btn_view)

        btn_csv = QtWidgets.QPushButton("Export CSV")
        btn_csv.clicked.connect(self._export_csv)
        roi_bar.addWidget(btn_csv)

        roi_bar.addStretch()
        self.frame_info_label = QtWidgets.QLabel("Frame: -- | Max: -- DN")
        self.frame_info_label.setStyleSheet("color: #444444; font-weight: bold;")
        roi_bar.addWidget(self.frame_info_label)

        self.img_view = pg.PlotWidget()
        self.img_view.setAspectLocked(True)
        self.img_view.invertY(True)
        self.img_view.setLabel("left", "Y (px)")
        self.img_view.setLabel("bottom", "X (px)")
        self.img_item = pg.ImageItem()
        self.img_view.addItem(self.img_item)
        left_panel.addWidget(self.img_view)

        self.line_roi = pg.LineSegmentROI(
            [[100, 100], [500, 100]],
            pen=pg.mkPen("#00ff00", width=2),
        )
        self.img_view.addItem(self.line_roi)

        # ---------- Right Panel: FWHM Metrics, Plot & Data Table ----------
        right_panel = QtWidgets.QVBoxLayout()
        main_layout.addLayout(right_panel, stretch=2)

        metrics_box = QtWidgets.QGroupBox("Real-Time Gaussian Fit Results")
        metrics_layout = QtWidgets.QGridLayout(metrics_box)
        right_panel.addWidget(metrics_box)

        self.fwhm_label = QtWidgets.QLabel("FWHM: -- px  (-- µm)")
        self.fwhm_label.setStyleSheet(
            "font-size: 20px; font-weight: bold; color: #0055cc;"
        )
        metrics_layout.addWidget(self.fwhm_label, 0, 0, 1, 2)

        self.d1e2_label = QtWidgets.QLabel("1/e² Diameter (4σ): -- px  (-- µm)")
        self.center_label = QtWidgets.QLabel("Center (µ): -- px")
        self.amp_label = QtWidgets.QLabel("Amplitude: -- DN")
        self.base_label = QtWidgets.QLabel("Baseline (y₀): -- DN")
        self.r2_label = QtWidgets.QLabel("R²: --")
        self.sat_label = QtWidgets.QLabel("")
        self.sat_label.setStyleSheet("font-weight: bold; color: #cc0000;")

        metrics_layout.addWidget(self.d1e2_label, 1, 0, 1, 2)
        metrics_layout.addWidget(self.center_label, 2, 0)
        metrics_layout.addWidget(self.amp_label, 2, 1)
        metrics_layout.addWidget(self.base_label, 3, 0)
        metrics_layout.addWidget(self.r2_label, 3, 1)
        metrics_layout.addWidget(self.sat_label, 4, 0, 1, 2)

        self.profile_plot = pg.PlotWidget(title="Line Profile & Gaussian Fit")
        self.profile_plot.setLabel("left", "Brightness [DN]")
        self.profile_plot.setLabel("bottom", "Position (px)")
        self.profile_plot.showGrid(x=True, y=True, alpha=0.3)
        self.profile_plot.addLegend()

        self.raw_curve = self.profile_plot.plot(
            pen=pg.mkPen("#888888", width=1.5),
            symbol="o",
            symbolSize=4,
            symbolBrush="#666666",
            name="Raw [DN]",
        )
        self.fit_curve = self.profile_plot.plot(
            pen=pg.mkPen("#ff2222", width=2.5),
            name="Gaussian Fit",
        )
        self.fwhm_bar = self.profile_plot.plot(
            pen=pg.mkPen("#00aa00", width=2, style=QtCore.Qt.PenStyle.DashLine),
            name="FWHM",
        )
        right_panel.addWidget(self.profile_plot, stretch=2)

        self.table = QtWidgets.QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["Position", "Brightness [DN]", "Gaussian Fit"])
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        right_panel.addWidget(self.table, stretch=1)

    def _release_camera(self):
        if self.camera is not None:
            try:
                if self.camera.IsGrabbing():
                    self.camera.StopGrabbing()
                if self.camera.IsOpen():
                    self.camera.Close()
            except Exception:
                pass
            self.camera = None

    def _connect_camera(self):
        self._release_camera()
        self.roi_initialized = False

        if not HAS_PYPYLON:
            self.demo_mode = True
            self.status_label.setText("DEMO MODE (pypylon not installed)")
            self.status_label.setStyleSheet("font-weight: bold; color: #cc6600;")
            return

        try:
            # Initialize Pylon runtime first before creating ImageFormatConverter
            tl_factory = pylon.TlFactory.GetInstance()
            if self.converter is None:
                try:
                    conv = pylon.ImageFormatConverter()
                    conv.OutputPixelFormat = pylon.PixelType_Mono8
                    conv.OutputBitAlignment = pylon.OutputBitAlignment_MsbAligned
                    self.converter = conv
                except Exception:
                    self.converter = None

            devices = tl_factory.EnumerateDevices()
            if len(devices) == 0:
                self.demo_mode = True
                self.status_label.setText("DEMO MODE (No camera detected)")
                self.status_label.setStyleSheet("font-weight: bold; color: #cc6600;")
                return

            self.camera = pylon.InstantCamera(tl_factory.CreateFirstDevice())
            self.camera.Open()

            try:
                if hasattr(self.camera, "TriggerMode"):
                    self.camera.TriggerMode.SetValue("Off")
            except Exception:
                pass

            try:
                if hasattr(self.camera, "ExposureAuto"):
                    self.camera.ExposureAuto.SetValue("Off")
                if hasattr(self.camera, "ExposureTime"):
                    current_exp = self.camera.ExposureTime.GetValue()
                    self.exp_spin.blockSignals(True)
                    self.exp_spin.setValue(current_exp)
                    self.exp_spin.blockSignals(False)
            except Exception:
                pass

            try:
                if hasattr(self.camera, "GainAuto"):
                    self.camera.GainAuto.SetValue("Off")
                if hasattr(self.camera, "Gain"):
                    self.gain_spin.setRange(self.camera.Gain.Min, self.camera.Gain.Max)
                    current_gain = self.camera.Gain.GetValue()
                    self.gain_spin.blockSignals(True)
                    self.gain_spin.setValue(current_gain)
                    self.gain_spin.blockSignals(False)
            except Exception:
                pass

            self.camera.StartGrabbing(pylon.GrabStrategy_LatestImageOnly)
            model = self.camera.GetDeviceInfo().GetModelName()
            self.demo_mode = False
            self.status_label.setText(f"Connected: {model}")
            self.status_label.setStyleSheet("font-weight: bold; color: #00aa00;")
        except Exception as e:
            self._release_camera()
            self.demo_mode = True
            err_msg = str(e).splitlines()[0][:65]
            self.status_label.setText(f"DEMO MODE ({err_msg})")
            self.status_label.setStyleSheet("font-weight: bold; color: #cc6600;")

    def _set_exposure(self, val):
        if self.camera is not None and self.camera.IsOpen():
            try:
                if hasattr(self.camera, "ExposureTime"):
                    self.camera.ExposureTime.SetValue(float(val))
            except Exception as e:
                print(f"Cannot set exposure: {e}")

    def _set_gain(self, val):
        if self.camera is not None and self.camera.IsOpen():
            try:
                if hasattr(self.camera, "Gain"):
                    self.camera.Gain.SetValue(float(val))
            except Exception as e:
                print(f"Cannot set gain: {e}")

    def _set_pixel_pitch(self, val):
        self.pixel_pitch_um = float(val)

    def _get_roi_endpoints(self):
        handles = self.line_roi.getHandles()
        p1 = self.line_roi.mapToParent(handles[0].pos())
        p2 = self.line_roi.mapToParent(handles[1].pos())
        return p1.x(), p1.y(), p2.x(), p2.y()

    def _reset_view(self):
        h, w = self.last_frame_shape
        self.img_view.setRange(xRange=(0, w), yRange=(0, h), padding=0.02)

    def _reset_line(self, orientation="H"):
        h, w = self.last_frame_shape
        x1, y1, x2, y2 = self._get_roi_endpoints()
        cx = float(np.clip((x1 + x2) / 2.0, 0, w - 1))
        cy = float(np.clip((y1 + y2) / 2.0, 0, h - 1))
        half_len = max(np.hypot(x2 - x1, y2 - y1) / 2.0, 150.0)

        self.img_view.removeItem(self.line_roi)
        if orientation == "H":
            pts = [[max(0.0, cx - half_len), cy], [min(float(w - 1), cx + half_len), cy]]
        else:
            pts = [[cx, max(0.0, cy - half_len)], [cx, min(float(h - 1), cy + half_len)]]

        self.line_roi = pg.LineSegmentROI(pts, pen=pg.mkPen("#00ff00", width=2))
        self.img_view.addItem(self.line_roi)

    def _generate_demo_frame(self):
        h, w = 1200, 1920
        frame = np.random.normal(2.0, 0.8, (h, w)).clip(0, 255).astype(np.uint8)
        t = time.time()
        cx = 960.0 + 15.0 * np.sin(t * 0.8)
        cy = 600.0 + 10.0 * np.cos(t * 0.6)
        sigma = 15.0 + 2.0 * np.sin(t * 1.2)

        y0, y1 = int(cy - 120), int(cy + 120)
        x0, x1 = int(cx - 120), int(cx + 120)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        spot = 170.0 * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma ** 2))
        noise = np.random.normal(0, 2.0, spot.shape)
        frame[y0:y1, x0:x1] = np.clip(frame[y0:y1, x0:x1] + spot + noise, 0, 255).astype(np.uint8)
        return frame

    def _grab_frame(self):
        if self.demo_mode:
            return self._generate_demo_frame()

        if self.camera is not None and self.camera.IsGrabbing():
            grab_result = self.camera.RetrieveResult(50, pylon.TimeoutHandling_Return)
            if grab_result is None:
                return None
            try:
                if grab_result.GrabSucceeded():
                    if self.converter is not None:
                        try:
                            converted = self.converter.Convert(grab_result)
                            return converted.GetArray().copy()
                        except Exception:
                            pass
                    return grab_result.Array.copy()
                else:
                    self.frame_info_label.setText(f"Grab Error: {grab_result.ErrorCode}")
            finally:
                grab_result.Release()
        return None

    def _update_frame(self):
        frame = self._grab_frame()
        if frame is None:
            return

        if frame.ndim == 3:
            frame = np.mean(frame, axis=2).astype(np.uint8)

        h, w = frame.shape
        self.last_frame_shape = (h, w)

        if not self.roi_initialized:
            cx, cy = w / 2.0, h / 2.0
            half_len = w * 0.25
            self.img_view.removeItem(self.line_roi)
            self.line_roi = pg.LineSegmentROI(
                [[cx - half_len, cy], [cx + half_len, cy]],
                pen=pg.mkPen("#00ff00", width=2),
            )
            self.img_view.addItem(self.line_roi)
            self._reset_view()
            self.roi_initialized = True

        frame_min = int(np.min(frame))
        frame_max = int(np.max(frame))
        max_dn_limit = 255 if frame.dtype == np.uint8 else (4095 if frame_max <= 4095 else 65535)
        self.frame_info_label.setText(f"Frame: {w}×{h} | Max: {frame_max} DN")

        if self.auto_contrast_cb.isChecked():
            disp_max = max(frame_max, frame_min + 1)
            self.img_item.setImage(frame, autoLevels=False, levels=(frame_min, disp_max))
        else:
            self.img_item.setImage(frame, autoLevels=False, levels=(0, max_dn_limit))

        if self.auto_track_cb.isChecked():
            smoothed = gaussian_filter(frame[::4, ::4].astype(np.float32), sigma=1.5)
            if float(np.max(smoothed) - np.min(smoothed)) > 3.0:
                py_s, px_s = np.unravel_index(np.argmax(smoothed), smoothed.shape)
                peak_x = float(np.clip(px_s * 4.0, 0, w - 1))
                peak_y = float(np.clip(py_s * 4.0, 0, h - 1))
                x1, y1, x2, y2 = self._get_roi_endpoints()
                mx, my = (x1 + x2) / 2.0, (y1 + y2) / 2.0
                self.line_roi.setPos(
                    self.line_roi.pos() + QtCore.QPointF(peak_x - mx, peak_y - my)
                )

        x1, y1, x2, y2 = self._get_roi_endpoints()
        length = float(np.hypot(x2 - x1, y2 - y1))
        if length < 4:
            return

        num_pts = int(round(length)) + 1
        xs = np.clip(np.linspace(x1, x2, num_pts), 0, w - 1)
        ys = np.clip(np.linspace(y1, y2, num_pts), 0, h - 1)
        brightness = map_coordinates(frame.astype(np.float64), [ys, xs], order=1, mode="nearest")

        if abs(y2 - y1) < 1.0:
            pos = xs
            self.profile_plot.setLabel("bottom", "Position X (px)")
        elif abs(x2 - x1) < 1.0:
            pos = ys
            self.profile_plot.setLabel("bottom", "Position Y (px)")
        else:
            pos = np.linspace(0.0, length, num_pts)
            self.profile_plot.setLabel("bottom", "Distance along line (px)")

        if np.max(brightness) >= max_dn_limit:
            self.sat_label.setText(f"⚠ Signal Saturated ({max_dn_limit} DN)! Reduce Exposure/Gain.")
        else:
            self.sat_label.setText("")

        self.raw_curve.setData(pos, brightness)
        result = fit_gaussian_profile(pos, brightness)

        if result is not None:
            popt, y_fit, fwhm_px, r2 = result
            y0, amp, mu, sigma = popt
            fwhm_um = fwhm_px * self.pixel_pitch_um
            d1e2_px = 4.0 * sigma
            d1e2_um = d1e2_px * self.pixel_pitch_um

            pos_smooth = np.linspace(pos.min(), pos.max(), 200)
            self.fit_curve.setData(pos_smooth, gaussian_1d(pos_smooth, *popt))
            half_y = y0 + 0.5 * amp
            self.fwhm_bar.setData([mu - fwhm_px / 2.0, mu + fwhm_px / 2.0], [half_y, half_y])

            self.fwhm_label.setText(f"FWHM: {fwhm_px:.2f} px  ({fwhm_um:.2f} µm)")
            self.d1e2_label.setText(f"1/e² Diameter (4σ): {d1e2_px:.2f} px  ({d1e2_um:.2f} µm)")
            self.center_label.setText(f"Center (µ): {mu:.2f} px")
            self.amp_label.setText(f"Amplitude: {amp:.1f} DN")
            self.base_label.setText(f"Baseline (y₀): {y0:.1f} DN")
            self.r2_label.setText(f"R²: {r2:.4f}")

            self.last_profile_data = (pos, brightness, y_fit)
        else:
            self.fit_curve.clear()
            self.fwhm_bar.clear()
            self.fwhm_label.setText("FWHM: Fit Failed (Place line across beam spot)")
            self.last_profile_data = (pos, brightness, np.full_like(brightness, np.nan))

        self.frame_count += 1
        if self.frame_count % 5 == 0 and self.last_profile_data is not None:
            self._update_table(*self.last_profile_data)

    def _update_table(self, pos, brightness, y_fit):
        self.table.setUpdatesEnabled(False)
        self.table.setRowCount(len(pos))
        for i, (p, b, f) in enumerate(zip(pos, brightness, y_fit)):
            self.table.setItem(i, 0, QtWidgets.QTableWidgetItem(f"{p:.1f}"))
            self.table.setItem(i, 1, QtWidgets.QTableWidgetItem(f"{b:.1f}"))
            fit_str = f"{f:.2f}" if not np.isnan(f) else "-"
            self.table.setItem(i, 2, QtWidgets.QTableWidgetItem(fit_str))
        self.table.setUpdatesEnabled(True)

    def _export_csv(self):
        if self.last_profile_data is None:
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save Profile CSV", "line_profile_fwhm.csv", "CSV Files (*.csv)"
        )
        if not path:
            return
        pos, brightness, y_fit = self.last_profile_data
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["Position_px", "Brightness_DN", "Gaussian_Fit_DN"])
            for p, b, g in zip(pos, brightness, y_fit):
                writer.writerow([f"{p:.3f}", f"{b:.3f}", f"{g:.3f}"])

    def closeEvent(self, event):
        self.timer.stop()
        self._release_camera()
        event.accept()


if __name__ == "__main__":
    app = QtWidgets.QApplication(sys.argv)
    window = BaslerFWHMProfiler()
    window.show()
    sys.exit(app.exec())