# -*- coding: utf-8 -*-

################################################################################
## Form generated from reading UI file 'MainWindow_UI.ui'
##
## Created by: Qt User Interface Compiler version 6.12.0
##
## WARNING! All changes made in this file will be lost when recompiling UI file!
################################################################################

from PySide6.QtCore import (QCoreApplication, QDate, QDateTime, QLocale,
    QMetaObject, QObject, QPoint, QRect,
    QSize, QTime, QUrl, Qt)
from PySide6.QtGui import (QBrush, QColor, QConicalGradient, QCursor,
    QFont, QFontDatabase, QGradient, QIcon,
    QImage, QKeySequence, QLinearGradient, QPainter,
    QPalette, QPixmap, QRadialGradient, QTransform)
from PySide6.QtWidgets import (QApplication, QCheckBox, QFrame, QGroupBox,
    QHBoxLayout, QLabel, QListWidget, QListWidgetItem,
    QMainWindow, QPushButton, QRadioButton, QSizePolicy,
    QSlider, QSpacerItem, QVBoxLayout, QWidget)

class Ui_MainWindow(object):
    def setupUi(self, MainWindow):
        if not MainWindow.objectName():
            MainWindow.setObjectName(u"MainWindow")
        MainWindow.resize(1280, 720)
        MainWindow.setMinimumSize(QSize(1024, 600))
        self.wgt_main = QWidget(MainWindow)
        self.wgt_main.setObjectName(u"wgt_main")
        self.wgt_main.setStyleSheet(u"#frm_main{\n"
"background-color : #282828;\n"
"}")
        self.verticalLayout_2 = QVBoxLayout(self.wgt_main)
        self.verticalLayout_2.setObjectName(u"verticalLayout_2")
        self.verticalLayout_2.setContentsMargins(0, 0, 0, 0)
        self.frm_main = QFrame(self.wgt_main)
        self.frm_main.setObjectName(u"frm_main")
        self.lyt_main = QVBoxLayout(self.frm_main)
        self.lyt_main.setObjectName(u"lyt_main")
        self.lyt_main.setContentsMargins(15, 15, 15, 15)
        self.frm_middle_content = QFrame(self.frm_main)
        self.frm_middle_content.setObjectName(u"frm_middle_content")
        self.frm_middle_content.setStyleSheet(u"#frm_left_menu{\n"
"background-color: #3A3A3A;\n"
"border: 1px solid white;\n"
"border-radius:10px;\n"
"}\n"
"\n"
"#frm_right_scene{\n"
"background-color:#5d5d5d;\n"
"border: 1px solid white;\n"
"border-radius:10px;\n"
"}\n"
"\n"
"#frm_left_menu_source, #frm_left_menu_view{\n"
"background-color: #5d5d5d;\n"
"border-radius:10px;\n"
"}\n"
"\n"
"#frm_scene_top, #frm_scene_bottom{\n"
"background-color: #5d5d5d;\n"
"border: none;\n"
"}\n"
"\n"
"#frm_compass, #frm_detection, #frm_bars, #frm_spectrogram, #frm_log{\n"
"background-color: #3A3A3A;\n"
"border-radius:10px;\n"
"}\n"
"\n"
"QLabel, QRadioButton, QCheckBox{\n"
"color: white;\n"
"background: transparent;\n"
"}\n"
"\n"
"QGroupBox{\n"
"color: white;\n"
"border: 1px solid #9a9a9a;\n"
"border-radius: 6px;\n"
"margin-top: 9px;\n"
"}\n"
"\n"
"QGroupBox::title{\n"
"subcontrol-origin: margin;\n"
"left: 8px;\n"
"padding: 0px 3px;\n"
"}\n"
"\n"
"#lbl_compass_title, #lbl_detection_title, #lbl_bars_title, #lbl_spectrogram_title, #lbl_log_title{\n"
"color: #FFA500;\n"
"fon"
                        "t-weight: bold;\n"
"}\n"
"\n"
"#lbl_detection_class{\n"
"color: #9a9a9a;\n"
"font-size: 30px;\n"
"font-weight: bold;\n"
"}\n"
"\n"
"#lbl_detection_confidence{\n"
"font-size: 20px;\n"
"}\n"
"\n"
"#lbl_detection_direction{\n"
"color: #FFA500;\n"
"font-size: 20px;\n"
"font-weight: bold;\n"
"}\n"
"\n"
"#lst_log{\n"
"background-color: #282828;\n"
"color: white;\n"
"border: 1px solid #9a9a9a;\n"
"border-radius: 6px;\n"
"font-family: monospace;\n"
"}\n"
"\n"
"QPushButton {\n"
"    background-color: qradialgradient(\n"
"        cx: 0.5, cy: 0.5, radius: 0.5,\n"
"        fx: 0.5, fy: 0.3,\n"
"        stop: 0 #FFA500,\n"
"        stop: 0.7 #FF8C00,\n"
"        stop: 1 #CC8400\n"
"    );\n"
"    border: 1px solid white;\n"
"    border-radius: 15px;\n"
"    color: black;\n"
"    font-weight: bold;\n"
"    padding: 8px;\n"
"    text-align: center;\n"
"}\n"
"\n"
"QPushButton:hover {\n"
"    background-color: qradialgradient(\n"
"        cx: 0.5, cy: 0.5, radius: 0.5,\n"
"        fx: 0.5, fy: 0.3,\n"
"        stop: 0 #FFD700"
                        ",\n"
"        stop: 0.7 #FFA500,\n"
"        stop: 1 #FF8C00\n"
"    );\n"
"}\n"
"\n"
"QPushButton:pressed {\n"
"    background-color: qradialgradient(\n"
"        cx: 0.5, cy: 0.5, radius: 0.5,\n"
"        fx: 0.5, fy: 0.3,\n"
"        stop: 0 #CC8400,\n"
"        stop: 0.7 #A65E00,\n"
"        stop: 1 #7A4600\n"
"    );\n"
"}\n"
"\n"
"QPushButton:checked {\n"
"    background-color: qradialgradient(\n"
"        cx: 0.5, cy: 0.5, radius: 0.5,\n"
"        fx: 0.5, fy: 0.3,\n"
"        stop: 0 #32CD32,\n"
"        stop: 0.7 #228B22,\n"
"        stop: 1 #006400\n"
"    );\n"
"}\n"
"\n"
"QPushButton:disabled {\n"
"    background-color: qradialgradient(\n"
"        cx: 0.5, cy: 0.5, radius: 0.5,\n"
"        fx: 0.5, fy: 0.3,\n"
"        stop: 0 #A0A0A0,\n"
"        stop: 0.7 #808080,\n"
"        stop: 1 #606060\n"
"    );\n"
"}\n"
"")
        self.lyt_middle_content = QHBoxLayout(self.frm_middle_content)
        self.lyt_middle_content.setSpacing(15)
        self.lyt_middle_content.setObjectName(u"lyt_middle_content")
        self.lyt_middle_content.setContentsMargins(0, 0, 0, 0)
        self.frm_left_menu = QFrame(self.frm_middle_content)
        self.frm_left_menu.setObjectName(u"frm_left_menu")
        self.frm_left_menu.setMinimumSize(QSize(180, 0))
        self.frm_left_menu.setMaximumSize(QSize(180, 16777215))
        self.lyt_left_menu = QVBoxLayout(self.frm_left_menu)
        self.lyt_left_menu.setSpacing(8)
        self.lyt_left_menu.setObjectName(u"lyt_left_menu")
        self.lyt_left_menu.setContentsMargins(6, 6, 6, 6)
        self.pbtn_menu_start = QPushButton(self.frm_left_menu)
        self.pbtn_menu_start.setObjectName(u"pbtn_menu_start")
        self.pbtn_menu_start.setMinimumSize(QSize(60, 34))
        self.pbtn_menu_start.setCheckable(True)

        self.lyt_left_menu.addWidget(self.pbtn_menu_start)

        self.frm_left_menu_source = QFrame(self.frm_left_menu)
        self.frm_left_menu_source.setObjectName(u"frm_left_menu_source")
        self.lyt_left_menu_source = QVBoxLayout(self.frm_left_menu_source)
        self.lyt_left_menu_source.setSpacing(6)
        self.lyt_left_menu_source.setObjectName(u"lyt_left_menu_source")
        self.lyt_left_menu_source.setContentsMargins(5, 5, 5, 8)
        self.gbx_left_menu_source = QGroupBox(self.frm_left_menu_source)
        self.gbx_left_menu_source.setObjectName(u"gbx_left_menu_source")
        self.lyt_source = QVBoxLayout(self.gbx_left_menu_source)
        self.lyt_source.setSpacing(4)
        self.lyt_source.setObjectName(u"lyt_source")
        self.lyt_source.setContentsMargins(5, 6, 3, 6)
        self.radioBtn_srcMic = QRadioButton(self.gbx_left_menu_source)
        self.radioBtn_srcMic.setObjectName(u"radioBtn_srcMic")

        self.lyt_source.addWidget(self.radioBtn_srcMic)

        self.radioBtn_srcFile = QRadioButton(self.gbx_left_menu_source)
        self.radioBtn_srcFile.setObjectName(u"radioBtn_srcFile")

        self.lyt_source.addWidget(self.radioBtn_srcFile)

        self.radioBtn_srcSim = QRadioButton(self.gbx_left_menu_source)
        self.radioBtn_srcSim.setObjectName(u"radioBtn_srcSim")
        self.radioBtn_srcSim.setChecked(True)

        self.lyt_source.addWidget(self.radioBtn_srcSim)


        self.lyt_left_menu_source.addWidget(self.gbx_left_menu_source)

        self.pbtn_menu_loadFile = QPushButton(self.frm_left_menu_source)
        self.pbtn_menu_loadFile.setObjectName(u"pbtn_menu_loadFile")
        self.pbtn_menu_loadFile.setMinimumSize(QSize(60, 34))

        self.lyt_left_menu_source.addWidget(self.pbtn_menu_loadFile)

        self.gbx_left_menu_engine = QGroupBox(self.frm_left_menu_source)
        self.gbx_left_menu_engine.setObjectName(u"gbx_left_menu_engine")
        self.lyt_engine = QVBoxLayout(self.gbx_left_menu_engine)
        self.lyt_engine.setSpacing(4)
        self.lyt_engine.setObjectName(u"lyt_engine")
        self.lyt_engine.setContentsMargins(5, 6, 3, 6)
        self.radioBtn_engCpu = QRadioButton(self.gbx_left_menu_engine)
        self.radioBtn_engCpu.setObjectName(u"radioBtn_engCpu")
        self.radioBtn_engCpu.setChecked(True)

        self.lyt_engine.addWidget(self.radioBtn_engCpu)

        self.radioBtn_engTidl = QRadioButton(self.gbx_left_menu_engine)
        self.radioBtn_engTidl.setObjectName(u"radioBtn_engTidl")

        self.lyt_engine.addWidget(self.radioBtn_engTidl)


        self.lyt_left_menu_source.addWidget(self.gbx_left_menu_engine)


        self.lyt_left_menu.addWidget(self.frm_left_menu_source)

        self.frm_left_menu_view = QFrame(self.frm_left_menu)
        self.frm_left_menu_view.setObjectName(u"frm_left_menu_view")
        self.lyt_left_menu_view = QVBoxLayout(self.frm_left_menu_view)
        self.lyt_left_menu_view.setSpacing(6)
        self.lyt_left_menu_view.setObjectName(u"lyt_left_menu_view")
        self.lyt_left_menu_view.setContentsMargins(5, 5, 5, 8)
        self.grpbx_view_detection = QGroupBox(self.frm_left_menu_view)
        self.grpbx_view_detection.setObjectName(u"grpbx_view_detection")
        self.lyt_view_detection = QVBoxLayout(self.grpbx_view_detection)
        self.lyt_view_detection.setSpacing(4)
        self.lyt_view_detection.setObjectName(u"lyt_view_detection")
        self.lyt_view_detection.setContentsMargins(5, 6, 3, 6)
        self.lbl_threshold = QLabel(self.grpbx_view_detection)
        self.lbl_threshold.setObjectName(u"lbl_threshold")

        self.lyt_view_detection.addWidget(self.lbl_threshold)

        self.sld_threshold = QSlider(self.grpbx_view_detection)
        self.sld_threshold.setObjectName(u"sld_threshold")
        self.sld_threshold.setMinimum(20)
        self.sld_threshold.setMaximum(95)
        self.sld_threshold.setValue(55)
        self.sld_threshold.setOrientation(Qt.Orientation.Horizontal)

        self.lyt_view_detection.addWidget(self.sld_threshold)


        self.lyt_left_menu_view.addWidget(self.grpbx_view_detection)

        self.grpbx_view_display = QGroupBox(self.frm_left_menu_view)
        self.grpbx_view_display.setObjectName(u"grpbx_view_display")
        self.lyt_view_display = QVBoxLayout(self.grpbx_view_display)
        self.lyt_view_display.setSpacing(4)
        self.lyt_view_display.setObjectName(u"lyt_view_display")
        self.lyt_view_display.setContentsMargins(5, 6, 3, 6)
        self.chbx_view_showDirection = QCheckBox(self.grpbx_view_display)
        self.chbx_view_showDirection.setObjectName(u"chbx_view_showDirection")
        self.chbx_view_showDirection.setChecked(True)

        self.lyt_view_display.addWidget(self.chbx_view_showDirection)

        self.chbx_view_showPowerMap = QCheckBox(self.grpbx_view_display)
        self.chbx_view_showPowerMap.setObjectName(u"chbx_view_showPowerMap")
        self.chbx_view_showPowerMap.setChecked(True)

        self.lyt_view_display.addWidget(self.chbx_view_showPowerMap)

        self.chbx_view_showSpectrogram = QCheckBox(self.grpbx_view_display)
        self.chbx_view_showSpectrogram.setObjectName(u"chbx_view_showSpectrogram")
        self.chbx_view_showSpectrogram.setChecked(True)

        self.lyt_view_display.addWidget(self.chbx_view_showSpectrogram)


        self.lyt_left_menu_view.addWidget(self.grpbx_view_display)

        self.grpbx_view_status = QGroupBox(self.frm_left_menu_view)
        self.grpbx_view_status.setObjectName(u"grpbx_view_status")
        self.lyt_view_status = QVBoxLayout(self.grpbx_view_status)
        self.lyt_view_status.setSpacing(4)
        self.lyt_view_status.setObjectName(u"lyt_view_status")
        self.lyt_view_status.setContentsMargins(5, 6, 3, 6)
        self.lbl_status_engine = QLabel(self.grpbx_view_status)
        self.lbl_status_engine.setObjectName(u"lbl_status_engine")

        self.lyt_view_status.addWidget(self.lbl_status_engine)

        self.lbl_status_latency = QLabel(self.grpbx_view_status)
        self.lbl_status_latency.setObjectName(u"lbl_status_latency")

        self.lyt_view_status.addWidget(self.lbl_status_latency)

        self.lbl_status_level = QLabel(self.grpbx_view_status)
        self.lbl_status_level.setObjectName(u"lbl_status_level")

        self.lyt_view_status.addWidget(self.lbl_status_level)

        self.lbl_status_truth = QLabel(self.grpbx_view_status)
        self.lbl_status_truth.setObjectName(u"lbl_status_truth")
        self.lbl_status_truth.setWordWrap(True)

        self.lyt_view_status.addWidget(self.lbl_status_truth)


        self.lyt_left_menu_view.addWidget(self.grpbx_view_status)


        self.lyt_left_menu.addWidget(self.frm_left_menu_view)

        self.verticalSpacer = QSpacerItem(20, 20, QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Expanding)

        self.lyt_left_menu.addItem(self.verticalSpacer)

        self.pbtn_menu_clearLog = QPushButton(self.frm_left_menu)
        self.pbtn_menu_clearLog.setObjectName(u"pbtn_menu_clearLog")
        self.pbtn_menu_clearLog.setMinimumSize(QSize(60, 34))

        self.lyt_left_menu.addWidget(self.pbtn_menu_clearLog)

        self.pbtn_menu_close = QPushButton(self.frm_left_menu)
        self.pbtn_menu_close.setObjectName(u"pbtn_menu_close")
        self.pbtn_menu_close.setMinimumSize(QSize(60, 34))

        self.lyt_left_menu.addWidget(self.pbtn_menu_close)


        self.lyt_middle_content.addWidget(self.frm_left_menu)

        self.frm_right_scene = QFrame(self.frm_middle_content)
        self.frm_right_scene.setObjectName(u"frm_right_scene")
        self.lyt_right_scene = QVBoxLayout(self.frm_right_scene)
        self.lyt_right_scene.setSpacing(8)
        self.lyt_right_scene.setObjectName(u"lyt_right_scene")
        self.lyt_right_scene.setContentsMargins(9, 9, 9, 9)
        self.frm_scene_top = QFrame(self.frm_right_scene)
        self.frm_scene_top.setObjectName(u"frm_scene_top")
        sizePolicy = QSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        sizePolicy.setHorizontalStretch(0)
        sizePolicy.setVerticalStretch(0)
        sizePolicy.setHeightForWidth(self.frm_scene_top.sizePolicy().hasHeightForWidth())
        self.frm_scene_top.setSizePolicy(sizePolicy)
        self.lyt_scene_top = QHBoxLayout(self.frm_scene_top)
        self.lyt_scene_top.setSpacing(8)
        self.lyt_scene_top.setObjectName(u"lyt_scene_top")
        self.lyt_scene_top.setContentsMargins(0, 0, 0, 0)
        self.frm_compass = QFrame(self.frm_scene_top)
        self.frm_compass.setObjectName(u"frm_compass")
        sizePolicy.setHeightForWidth(self.frm_compass.sizePolicy().hasHeightForWidth())
        self.frm_compass.setSizePolicy(sizePolicy)
        self.frm_compass.setFrameShape(QFrame.Shape.StyledPanel)
        self.lyt_compass = QVBoxLayout(self.frm_compass)
        self.lyt_compass.setSpacing(4)
        self.lyt_compass.setObjectName(u"lyt_compass")
        self.lyt_compass.setContentsMargins(6, 6, 6, 6)
        self.lbl_compass_title = QLabel(self.frm_compass)
        self.lbl_compass_title.setObjectName(u"lbl_compass_title")
        self.lbl_compass_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_compass_title.setMaximumSize(QSize(16777215, 22))

        self.lyt_compass.addWidget(self.lbl_compass_title)


        self.lyt_scene_top.addWidget(self.frm_compass)

        self.frm_detection = QFrame(self.frm_scene_top)
        self.frm_detection.setObjectName(u"frm_detection")
        sizePolicy.setHeightForWidth(self.frm_detection.sizePolicy().hasHeightForWidth())
        self.frm_detection.setSizePolicy(sizePolicy)
        self.frm_detection.setFrameShape(QFrame.Shape.StyledPanel)
        self.lyt_detection = QVBoxLayout(self.frm_detection)
        self.lyt_detection.setSpacing(4)
        self.lyt_detection.setObjectName(u"lyt_detection")
        self.lyt_detection.setContentsMargins(6, 6, 6, 6)
        self.lbl_detection_title = QLabel(self.frm_detection)
        self.lbl_detection_title.setObjectName(u"lbl_detection_title")
        self.lbl_detection_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_detection_title.setMaximumSize(QSize(16777215, 22))

        self.lyt_detection.addWidget(self.lbl_detection_title)

        self.verticalSpacer_2 = QSpacerItem(20, 20, QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Expanding)

        self.lyt_detection.addItem(self.verticalSpacer_2)

        self.lbl_detection_class = QLabel(self.frm_detection)
        self.lbl_detection_class.setObjectName(u"lbl_detection_class")
        self.lbl_detection_class.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.lyt_detection.addWidget(self.lbl_detection_class)

        self.lbl_detection_confidence = QLabel(self.frm_detection)
        self.lbl_detection_confidence.setObjectName(u"lbl_detection_confidence")
        self.lbl_detection_confidence.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.lyt_detection.addWidget(self.lbl_detection_confidence)

        self.lbl_detection_direction = QLabel(self.frm_detection)
        self.lbl_detection_direction.setObjectName(u"lbl_detection_direction")
        self.lbl_detection_direction.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.lyt_detection.addWidget(self.lbl_detection_direction)

        self.verticalSpacer_3 = QSpacerItem(20, 20, QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Expanding)

        self.lyt_detection.addItem(self.verticalSpacer_3)


        self.lyt_scene_top.addWidget(self.frm_detection)

        self.frm_bars = QFrame(self.frm_scene_top)
        self.frm_bars.setObjectName(u"frm_bars")
        sizePolicy.setHeightForWidth(self.frm_bars.sizePolicy().hasHeightForWidth())
        self.frm_bars.setSizePolicy(sizePolicy)
        self.frm_bars.setFrameShape(QFrame.Shape.StyledPanel)
        self.lyt_bars = QVBoxLayout(self.frm_bars)
        self.lyt_bars.setSpacing(4)
        self.lyt_bars.setObjectName(u"lyt_bars")
        self.lyt_bars.setContentsMargins(6, 6, 6, 6)
        self.lbl_bars_title = QLabel(self.frm_bars)
        self.lbl_bars_title.setObjectName(u"lbl_bars_title")
        self.lbl_bars_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_bars_title.setMaximumSize(QSize(16777215, 22))

        self.lyt_bars.addWidget(self.lbl_bars_title)


        self.lyt_scene_top.addWidget(self.frm_bars)

        self.lyt_scene_top.setStretch(0, 4)
        self.lyt_scene_top.setStretch(1, 3)
        self.lyt_scene_top.setStretch(2, 4)

        self.lyt_right_scene.addWidget(self.frm_scene_top)

        self.frm_scene_bottom = QFrame(self.frm_right_scene)
        self.frm_scene_bottom.setObjectName(u"frm_scene_bottom")
        sizePolicy.setHeightForWidth(self.frm_scene_bottom.sizePolicy().hasHeightForWidth())
        self.frm_scene_bottom.setSizePolicy(sizePolicy)
        self.lyt_scene_bottom = QHBoxLayout(self.frm_scene_bottom)
        self.lyt_scene_bottom.setSpacing(8)
        self.lyt_scene_bottom.setObjectName(u"lyt_scene_bottom")
        self.lyt_scene_bottom.setContentsMargins(0, 0, 0, 0)
        self.frm_spectrogram = QFrame(self.frm_scene_bottom)
        self.frm_spectrogram.setObjectName(u"frm_spectrogram")
        sizePolicy.setHeightForWidth(self.frm_spectrogram.sizePolicy().hasHeightForWidth())
        self.frm_spectrogram.setSizePolicy(sizePolicy)
        self.frm_spectrogram.setFrameShape(QFrame.Shape.StyledPanel)
        self.lyt_spectrogram = QVBoxLayout(self.frm_spectrogram)
        self.lyt_spectrogram.setSpacing(4)
        self.lyt_spectrogram.setObjectName(u"lyt_spectrogram")
        self.lyt_spectrogram.setContentsMargins(6, 6, 6, 6)
        self.lbl_spectrogram_title = QLabel(self.frm_spectrogram)
        self.lbl_spectrogram_title.setObjectName(u"lbl_spectrogram_title")
        self.lbl_spectrogram_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_spectrogram_title.setMaximumSize(QSize(16777215, 22))

        self.lyt_spectrogram.addWidget(self.lbl_spectrogram_title)


        self.lyt_scene_bottom.addWidget(self.frm_spectrogram)

        self.frm_log = QFrame(self.frm_scene_bottom)
        self.frm_log.setObjectName(u"frm_log")
        sizePolicy.setHeightForWidth(self.frm_log.sizePolicy().hasHeightForWidth())
        self.frm_log.setSizePolicy(sizePolicy)
        self.frm_log.setFrameShape(QFrame.Shape.StyledPanel)
        self.lyt_log = QVBoxLayout(self.frm_log)
        self.lyt_log.setSpacing(4)
        self.lyt_log.setObjectName(u"lyt_log")
        self.lyt_log.setContentsMargins(6, 6, 6, 6)
        self.lbl_log_title = QLabel(self.frm_log)
        self.lbl_log_title.setObjectName(u"lbl_log_title")
        self.lbl_log_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_log_title.setMaximumSize(QSize(16777215, 22))

        self.lyt_log.addWidget(self.lbl_log_title)

        self.lst_log = QListWidget(self.frm_log)
        self.lst_log.setObjectName(u"lst_log")

        self.lyt_log.addWidget(self.lst_log)


        self.lyt_scene_bottom.addWidget(self.frm_log)

        self.lyt_scene_bottom.setStretch(0, 7)
        self.lyt_scene_bottom.setStretch(1, 4)

        self.lyt_right_scene.addWidget(self.frm_scene_bottom)

        self.lyt_right_scene.setStretch(0, 5)
        self.lyt_right_scene.setStretch(1, 4)

        self.lyt_middle_content.addWidget(self.frm_right_scene)


        self.lyt_main.addWidget(self.frm_middle_content)


        self.verticalLayout_2.addWidget(self.frm_main)

        MainWindow.setCentralWidget(self.wgt_main)

        self.retranslateUi(MainWindow)

        QMetaObject.connectSlotsByName(MainWindow)
    # setupUi

    def retranslateUi(self, MainWindow):
        MainWindow.setWindowTitle(QCoreApplication.translate("MainWindow", u"MechEar: Acoustic Awareness", None))
        self.pbtn_menu_start.setText(QCoreApplication.translate("MainWindow", u"Start", None))
        self.gbx_left_menu_source.setTitle(QCoreApplication.translate("MainWindow", u"Source", None))
        self.radioBtn_srcMic.setText(QCoreApplication.translate("MainWindow", u"Microphone", None))
        self.radioBtn_srcFile.setText(QCoreApplication.translate("MainWindow", u"File", None))
        self.radioBtn_srcSim.setText(QCoreApplication.translate("MainWindow", u"Simulation", None))
        self.pbtn_menu_loadFile.setText(QCoreApplication.translate("MainWindow", u"Load File", None))
        self.gbx_left_menu_engine.setTitle(QCoreApplication.translate("MainWindow", u"Engine", None))
        self.radioBtn_engCpu.setText(QCoreApplication.translate("MainWindow", u"CPU", None))
        self.radioBtn_engTidl.setText(QCoreApplication.translate("MainWindow", u"Accelerator", None))
        self.grpbx_view_detection.setTitle(QCoreApplication.translate("MainWindow", u"Detection", None))
        self.lbl_threshold.setText(QCoreApplication.translate("MainWindow", u"Threshold: 55%", None))
        self.grpbx_view_display.setTitle(QCoreApplication.translate("MainWindow", u"Display", None))
        self.chbx_view_showDirection.setText(QCoreApplication.translate("MainWindow", u"Show Direction", None))
        self.chbx_view_showPowerMap.setText(QCoreApplication.translate("MainWindow", u"Show Power Map", None))
        self.chbx_view_showSpectrogram.setText(QCoreApplication.translate("MainWindow", u"Show Spectrogram", None))
        self.grpbx_view_status.setTitle(QCoreApplication.translate("MainWindow", u"Status", None))
        self.lbl_status_engine.setText(QCoreApplication.translate("MainWindow", u"Engine: -", None))
        self.lbl_status_latency.setText(QCoreApplication.translate("MainWindow", u"Latency: -", None))
        self.lbl_status_level.setText(QCoreApplication.translate("MainWindow", u"Level: -", None))
        self.lbl_status_truth.setText("")
        self.pbtn_menu_clearLog.setText(QCoreApplication.translate("MainWindow", u"Clear Log", None))
        self.pbtn_menu_close.setText(QCoreApplication.translate("MainWindow", u"Close", None))
        self.lbl_compass_title.setText(QCoreApplication.translate("MainWindow", u"Direction", None))
        self.lbl_detection_title.setText(QCoreApplication.translate("MainWindow", u"Detected Sound", None))
        self.lbl_detection_class.setText(QCoreApplication.translate("MainWindow", u"-", None))
        self.lbl_detection_confidence.setText("")
        self.lbl_detection_direction.setText("")
        self.lbl_bars_title.setText(QCoreApplication.translate("MainWindow", u"Class Probabilities", None))
        self.lbl_spectrogram_title.setText(QCoreApplication.translate("MainWindow", u"Spectrogram (last 4 s)", None))
        self.lbl_log_title.setText(QCoreApplication.translate("MainWindow", u"Event Log", None))
    # retranslateUi

