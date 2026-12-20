# MechEar live application

Qt (PySide6) window that listens, classifies the sound and shows where it comes from.

    python3 app/main.py                           # PC: simulation source, no hardware needed
    python3 app/main.py --source mic --autostart  # microphone
    QT_QPA_PLATFORM=linuxfb python3 app/main.py --fullscreen --source mic --autostart   # board, HDMI, no desktop

Settings: `configs/live.yaml`. Packages: `requirements-board.txt`.

## Layout

| Path | Role |
|---|---|
| `app/main.py` | entry point |
| `app/Windows/MainWindow/MainWindow_UI.ui` | Qt Designer file; recompile with `pyside6-uic MainWindow_UI.ui -o MainWindow_UI.py` |
| `app/Windows/MainWindow/MainWindow_Form.py` | window, adds the custom widgets, connects signals |
| `app/Windows/MainWindow/MainWindow_Controller.py` | button handlers and the slots that receive worker results |
| `app/Windows/Custom/` | compass, class bars and spectrogram widgets |
| `app/System/Workers.py` | the three worker threads |
| `app/System/Pipeline.py` | builds source, classifier, direction estimator and threads for one run |
| `mechear/engine.py` | ONNX Runtime classifier (CPU or TIDL) |
| `mechear/doa.py` | SRP-PHAT azimuth estimation, free-field and rigid-cylinder delay models |
| `mechear/sources.py` | microphone, file and simulation sources |
| `scripts/board_check.py` | checks without a display: latency, audio devices, channel levels |

## Threads

| Thread | Period | Job |
|---|---|---|
| CaptureWorker | 100 ms | reads audio, removes DC, writes the ring buffer |
| ClassifyWorker | 0.5 s | last 4 s -> log-mel -> network -> smoothed probabilities |
| DoaWorker | 0.2 s | last 0.4 s of all channels -> azimuth |
| GUI thread | - | drawing only; receives results through Qt signals |

## Sources

- **Microphone**: ALSA device from `audio.device`. With one channel the direction panel stays off.
- **File**: a 16 kHz wav played in a loop; files with one channel per microphone also give a direction.
- **Simulation**: dataset clips turned into a multi-channel scene, each clip from a new azimuth
  (`sim` section; set `noise_file` to add platform noise). The status box shows the true azimuth.

## Not verified yet

- Nothing here has run on the board. `Accelerator` needs compiled TIDL artifacts in
  `engine.tidl_options.artifacts_folder`; without them the application falls back to the CPU and says so.
- A crash was reported once under WSL (abort inside a paint call) and could not be reproduced; under WSL try
  `QT_QPA_PLATFORM=xcb python3 app/main.py`.
- The Microphone source has not been tested with the INMP441 array (the McASP0 overlay does not exist yet).
- The network always picks one of its classes; silence is rejected only by the level gate
  (`classifier.min_level_dbfs`) and the probability threshold.
