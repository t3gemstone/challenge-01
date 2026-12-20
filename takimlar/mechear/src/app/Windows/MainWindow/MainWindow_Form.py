from PySide6.QtWidgets import QMainWindow

from Windows.Custom.ME_ClassBarsWidget import ME_ClassBarsWidget
from Windows.Custom.ME_CompassWidget import ME_CompassWidget
from Windows.Custom.ME_SpectrogramWidget import ME_SpectrogramWidget
from Windows.MainWindow.MainWindow_Controller import MainWindow_Controller, DisplayName
from Windows.MainWindow.MainWindow_UI import Ui_MainWindow


class MainWindow_Form(QMainWindow):
    def __init__(self, cfg, root, classes, mean, std):
        super(MainWindow_Form, self).__init__()
        self.ui = Ui_MainWindow()
        self.setup_ui = self.ui.setupUi(self)
        self.cntlr = MainWindow_Controller(self, self.ui, cfg, root, classes)
        self.initilizeComponent(cfg, classes, mean, std)
        return

    def initilizeComponent(self, cfg, classes, mean, std):
        # region custom widgets
        self.ui.wgt_compass = ME_CompassWidget(self.ui.frm_compass, cfg["doa"]["mic_angles_deg"])
        self.ui.lyt_compass.addWidget(self.ui.wgt_compass)
        self.ui.wgt_bars = ME_ClassBarsWidget(self.ui.frm_bars, [DisplayName(c) for c in classes])
        self.ui.lyt_bars.addWidget(self.ui.wgt_bars)
        self.ui.wgt_spectrogram = ME_SpectrogramWidget(self.ui.frm_spectrogram, mean, std)
        self.ui.lyt_spectrogram.addWidget(self.ui.wgt_spectrogram)
        # endregion

        # region initial values
        self.ui.sld_threshold.setValue(int(round(100 * cfg["classifier"]["threshold"])))
        self.cntlr.sld_threshold_valueChanged(self.ui.sld_threshold.value())
        self.ui.pbtn_menu_loadFile.setEnabled(False)
        # endregion

        # region buttons click
        self.ui.pbtn_menu_start.clicked.connect(self.cntlr.pbtn_menu_start_clicked)
        self.ui.pbtn_menu_loadFile.clicked.connect(self.cntlr.pbtn_menu_loadFile_clicked)
        self.ui.pbtn_menu_clearLog.clicked.connect(self.cntlr.pbtn_menu_clearLog_clicked)
        self.ui.pbtn_menu_close.clicked.connect(self.cntlr.pbtn_menu_close_clicked)
        self.ui.radioBtn_srcMic.clicked.connect(self.cntlr.radioBtn_source_clicked)
        self.ui.radioBtn_srcFile.clicked.connect(self.cntlr.radioBtn_source_clicked)
        self.ui.radioBtn_srcSim.clicked.connect(self.cntlr.radioBtn_source_clicked)
        self.ui.sld_threshold.valueChanged.connect(self.cntlr.sld_threshold_valueChanged)
        self.ui.chbx_view_showDirection.clicked.connect(self.cntlr.chbx_view_clicked)
        self.ui.chbx_view_showPowerMap.clicked.connect(self.cntlr.chbx_view_clicked)
        self.ui.chbx_view_showSpectrogram.clicked.connect(self.cntlr.chbx_view_clicked)
        # endregion
        return

    def closeEvent(self, event):
        self.cntlr.StopPipeline()
        event.accept()
