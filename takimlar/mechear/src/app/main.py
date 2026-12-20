#!/usr/bin/env python3
"""MechEar live application.

    python3 app/main.py                  window
    python3 app/main.py --fullscreen     HDMI display on the board
    python3 app/main.py --autostart      start listening immediately with the selected source

Without a desktop on the board, choose the Qt platform before starting, for example:
    QT_QPA_PLATFORM=linuxfb python3 app/main.py --fullscreen
"""
import argparse
import faulthandler
import json
import os
import sys

APP_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(APP_DIR)
sys.path.insert(0, APP_DIR)
sys.path.insert(0, ROOT)

from PySide6.QtWidgets import QApplication  # noqa: E402

from System.Pipeline import LoadConfig  # noqa: E402
from Windows.MainWindow.MainWindow_Form import MainWindow_Form  # noqa: E402


def main():
    faulthandler.enable()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", help="default: configs/live.yaml")
    ap.add_argument("--source", choices=["mic", "file", "sim"], help="source selected at start-up")
    ap.add_argument("--engine", choices=["cpu", "tidl"], help="engine selected at start-up")
    ap.add_argument("--fullscreen", action="store_true")
    ap.add_argument("--autostart", action="store_true")
    a, qt_args = ap.parse_known_args()

    cfg = LoadConfig(ROOT, a.config)
    model = cfg["model"] if os.path.isabs(cfg["model"]) else os.path.join(ROOT, cfg["model"])
    meta = json.load(open(os.path.join(os.path.dirname(model), "model_meta.json")))

    app = QApplication([sys.argv[0]] + qt_args)
    window = MainWindow_Form(cfg, ROOT, meta["classes"], meta["mean"], meta["std"])
    ui = window.ui
    if a.source:
        {"mic": ui.radioBtn_srcMic, "file": ui.radioBtn_srcFile, "sim": ui.radioBtn_srcSim}[a.source].setChecked(True)
        window.cntlr.radioBtn_source_clicked()
    if a.engine:
        {"cpu": ui.radioBtn_engCpu, "tidl": ui.radioBtn_engTidl}[a.engine].setChecked(True)
    window.showFullScreen() if a.fullscreen else window.show()
    if a.autostart:
        ui.pbtn_menu_start.setChecked(True)
        window.cntlr.pbtn_menu_start_clicked()
    import signal; signal.signal(signal.SIGINT, signal.SIG_DFL)
    _rc = app.exec(); os._exit(_rc)


if __name__ == "__main__":
    main()
