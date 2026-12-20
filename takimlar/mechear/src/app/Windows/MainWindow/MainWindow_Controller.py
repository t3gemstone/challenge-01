import math
import time

from PySide6.QtWidgets import QFileDialog, QMainWindow, QMessageBox

from System.Pipeline import Pipeline
from Windows.MainWindow.MainWindow_UI import Ui_MainWindow

DISPLAY_NAMES = {"speech_tr": "Speech (TR)", "speech_en": "Speech (EN)"}


def DisplayName(label):
    return DISPLAY_NAMES.get(label, label.replace("_", " ").capitalize())


class MainWindow_Controller():
    def __init__(self, mainWindow: QMainWindow, ui: Ui_MainWindow, cfg, root, classes):
        self.mainWindow = mainWindow
        self.ui = ui
        self.cfg = cfg
        self.root = root
        self.classes = classes
        self.pipeline = None
        self.threshold = cfg["classifier"]["threshold"]
        self.detected = -1                 # index of the class being reported, -1 = none
        self.azimuth = None                # smoothed direction in degrees
        self.azimuth_time = 0.0
        return

    # region start / stop
    def pbtn_menu_start_clicked(self):
        if self.ui.pbtn_menu_start.isChecked():
            self.StartPipeline()
        else:
            self.StopPipeline()
        return

    def StartPipeline(self):
        source = "mic" if self.ui.radioBtn_srcMic.isChecked() else "file" if self.ui.radioBtn_srcFile.isChecked() else "sim"
        provider = "tidl" if self.ui.radioBtn_engTidl.isChecked() else "cpu"
        if source == "file" and not self.cfg["audio"].get("file"):
            self.ShowError("Choose a wav file with Load File first.")
            return
        try:
            self.pipeline = Pipeline(self.cfg, self.root, source, provider)
        except Exception as e:
            self.pipeline = None
            self.ShowError(f"{type(e).__name__}: {e}")
            return

        self.pipeline.capture.sig_level.connect(self.OnLevel)
        self.pipeline.capture.sig_truth.connect(self.OnTruth)
        self.pipeline.classify.sig_result.connect(self.OnResult)
        if self.pipeline.doa is not None:
            self.pipeline.doa.sig_direction.connect(self.OnDirection)
        for w in self.pipeline.Workers():
            w.sig_error.connect(self.OnWorkerError)

        c = self.pipeline.classifier
        self.ui.lbl_status_engine.setText(f"Engine: {c.provider}")
        if c.note:
            self.AddLog(c.note)
        if self.pipeline.doa is None:
            self.AddLog(f"Direction off: source has {self.pipeline.source.channels} channel(s)")
        self.ui.frm_left_menu_source.setEnabled(False)
        self.ui.pbtn_menu_start.setText("Stop")
        self.pipeline.Start()
        return

    def StopPipeline(self):
        if self.pipeline is not None:
            self.pipeline.Stop()
            self.pipeline = None
        self.detected, self.azimuth = -1, None
        self.ui.frm_left_menu_source.setEnabled(True)
        self.ui.pbtn_menu_start.setChecked(False)
        self.ui.pbtn_menu_start.setText("Start")
        self.ui.wgt_compass.Clear()
        self.ui.wgt_bars.Clear()
        self.ShowNoEvent()
        self.ui.lbl_status_truth.setText("")
        return

    def ShowError(self, text):
        self.ui.pbtn_menu_start.setChecked(False)
        QMessageBox.warning(self.mainWindow, "MechEar", text)
        return

    def OnWorkerError(self, text):
        self.AddLog(text)
        self.StopPipeline()
        QMessageBox.warning(self.mainWindow, "MechEar", text)
        return
    # endregion

    # region worker signals (these run in the GUI thread)
    def OnLevel(self, level_db):
        drops = getattr(self.pipeline.source, "overflows", 0) if self.pipeline is not None else 0
        self.ui.lbl_status_level.setText(f"Level: {level_db:.0f} dBFS" + (f"\nDropped blocks: {drops}" if drops else ""))
        return

    def OnTruth(self, truth):
        if truth is not None:
            self.ui.lbl_status_truth.setText(f"Playing: {truth[0]}\nfrom {truth[1]:.0f}°")
        return

    def OnResult(self, r):
        probs = r["probs"]
        top = int(probs.argmax())
        detected = top if (r["active"] and probs[top] >= self.threshold) else -1
        self.ui.wgt_bars.SetValues(probs, detected)
        if self.ui.chbx_view_showSpectrogram.isChecked():
            self.ui.wgt_spectrogram.SetLogMel(r["logmel"])
        self.ui.lbl_status_latency.setText(f"Latency: {r['feature_ms'] + r['network_ms']:.0f} ms\n(features {r['feature_ms']:.0f} + network {r['network_ms']:.0f})")

        if detected >= 0:
            self.ui.lbl_detection_class.setText(DisplayName(self.classes[detected]))
            self.ui.lbl_detection_class.setStyleSheet("color: #32CD32;")
            self.ui.lbl_detection_confidence.setText(f"{100 * probs[detected]:.0f}%")
            direction = self.CurrentAzimuth()
            self.ui.lbl_detection_direction.setText("" if direction is None else f"from {round(direction) % 360}°")
            if detected != self.detected:
                where = "" if direction is None else f"  {round(direction) % 360:3d}°"
                self.AddLog(f"{DisplayName(self.classes[detected]):<16}{100 * probs[detected]:3.0f}%{where}")
        else:
            self.ShowNoEvent()
        self.detected = detected
        return

    def OnDirection(self, azimuth, sharpness, power_map):
        if not math.isfinite(azimuth):
            return
        if self.azimuth is None or time.monotonic() - self.azimuth_time > 1.5:
            self.azimuth = azimuth
        else:                                        # smooth on the circle, not on the number line
            a, b = math.radians(self.azimuth), math.radians(azimuth)
            self.azimuth = math.degrees(math.atan2(0.6 * math.sin(a) + 0.4 * math.sin(b), 0.6 * math.cos(a) + 0.4 * math.cos(b))) % 360.0
        self.azimuth_time = time.monotonic()
        self.ui.wgt_compass.SetDirection(self.azimuth, sharpness, power_map)
        return

    def CurrentAzimuth(self):
        if self.azimuth is None or time.monotonic() - self.azimuth_time > 1.5:
            return None
        return self.azimuth
    # endregion

    # region left menu
    def radioBtn_source_clicked(self):
        self.ui.pbtn_menu_loadFile.setEnabled(self.ui.radioBtn_srcFile.isChecked())
        return

    def pbtn_menu_loadFile_clicked(self):
        path, _ = QFileDialog.getOpenFileName(self.mainWindow, "Select audio file", self.root, "Wave files (*.wav)")
        if path:
            self.cfg["audio"]["file"] = path
            self.AddLog("File: " + path.replace("\\", "/").split("/")[-1])
        return

    def sld_threshold_valueChanged(self, value):
        self.threshold = value / 100.0
        self.ui.lbl_threshold.setText(f"Threshold: {value}%")
        return

    def chbx_view_clicked(self):
        self.ui.wgt_compass.show_direction = self.ui.chbx_view_showDirection.isChecked()
        self.ui.wgt_compass.show_power_map = self.ui.chbx_view_showPowerMap.isChecked()
        self.ui.wgt_compass.update()
        if not self.ui.chbx_view_showSpectrogram.isChecked():
            self.ui.wgt_spectrogram.Clear()
        return

    def pbtn_menu_clearLog_clicked(self):
        self.ui.lst_log.clear()
        return

    def pbtn_menu_close_clicked(self):
        confirm = QMessageBox.question(self.mainWindow, "Confirmation", "Are you sure you want to close the application?",
                                       QMessageBox.Yes | QMessageBox.No)
        if confirm == QMessageBox.Yes:
            self.mainWindow.close()
        return
    # endregion

    def ShowNoEvent(self):
        self.ui.lbl_detection_class.setText("-")
        self.ui.lbl_detection_class.setStyleSheet("")
        self.ui.lbl_detection_confidence.setText("")
        self.ui.lbl_detection_direction.setText("")
        return

    def AddLog(self, text):
        self.ui.lst_log.insertItem(0, time.strftime("%H:%M:%S") + "  " + text)
        while self.ui.lst_log.count() > 200:
            self.ui.lst_log.takeItem(self.ui.lst_log.count() - 1)
        return
