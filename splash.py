from __future__ import annotations

import os
import sys
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QFont, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

APP_VERSION = "2.1.0"


SPLASH_TEXT = (
    f"Developed by: Dr. Tiago Lima Bicalho Cruz\n\n"
    f"Version: {APP_VERSION}\n\n"
    f"Academic Background:\n"
    f"Ph.D. in Music (2020–2024)\n"
    f"Federal University of Minas Gerais (UFMG)\n"
    f"M.A. in Music\n"
    f"Postgraduate Specialization in Voice Clinics\n"
    f"B.Sc. in Speech-Language Therapy and Audiology\n\n"
    f"Teaching & Research:\n"
    f"Vocal coach, lecturer, and researcher in voice, singing, and acoustic analysis.\n\n"
    f"Acknowledgment of analytical concepts used in Vibrato Scope 2.0:\n"
    f"• The cents conversion framework referenced in the vibrato analysis literature follows "
    f"the formulation discussed by Herbst et al. (2017).\n\n"
    f"• The Rate of Frequency Change (RFC) concept discussed in this version is associated with "
    f"the literature cited in the thesis, especially Vatti et al. (2014), with related perceptual "
    f"discussion on rate-extent interaction by Wooding and Nix (2016).\n\n"
    f"Note:\n"
    f"The software implementation in Vibrato Scope 2.0 is an independent adaptation by "
    f"Dr. Tiago Lima Bicalho Cruz and is not an official release of any external thesis, paper, "
    f"or research group.\n\n"
    f"Disclaimer:\n"
    f"This software is provided as-is, without warranty of any kind. Analysis results are "
    f"approximate and should be interpreted carefully.\n\n"
    f"License:\n"
    f"Although this software is open source under the MIT license, the author kindly requests "
    f"that users do not redistribute altered versions without clearly identifying modifications.\n\n"
    f"Contact:\n"
    f"tiagolbc@gmail.com\n\n"
    f"Use the tool as-is and cite it appropriately when relevant.\n\n"
    f"© 2026 Dr. Tiago Lima Bicalho Cruz\n"
)


def _resource_path(relative_path: str) -> str:
    """Path of a bundled resource, in development and in a PyInstaller build."""
    import sys
    base = getattr(sys, "_MEIPASS", None)
    if base is None:
        base = Path(__file__).resolve().parent
    return str(Path(base) / relative_path)


class SplashDialog(QDialog):
    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setWindowTitle(f"About Vibrato Scope {APP_VERSION}")
        self.setModal(True)
        self.setFixedSize(920, 720)
        self._apply_theme()
        self._build_ui()
        self._center_on_screen()

    def _apply_theme(self) -> None:
        self.setStyleSheet(
            """
            QDialog {
                background: #06111f;
                color: #e8f1ff;
            }
            QFrame#Card {
                background: #10233a;
                border: 1px solid #284c78;
                border-radius: 16px;
            }
            QFrame#TopCard {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
                                            stop:0 #0c1b2e, stop:1 #122a45);
                border: 1px solid #284c78;
                border-radius: 16px;
            }
            QLabel#TitleLabel {
                color: #ffffff;
                font-size: 24px;
                font-weight: 700;
            }
            QLabel#SubtitleLabel {
                color: #9ec7ff;
                font-size: 14px;
                font-weight: 600;
            }
            QLabel#LogoFallback {
                color: #d7e7ff;
                font-size: 18px;
                font-weight: 700;
                background: #0f2036;
                border: 1px solid #284c78;
                border-radius: 12px;
                padding: 16px;
            }
            QTextEdit {
                background: #091726;
                color: #e7f0ff;
                border: 1px solid #284c78;
                border-radius: 14px;
                padding: 10px;
                selection-background-color: #1f4d85;
            }
            QPushButton {
                background: #14345a;
                color: #ffffff;
                border: 1px solid #2e6eb9;
                border-radius: 12px;
                padding: 10px 18px;
                font-size: 14px;
                font-weight: 700;
                min-width: 120px;
            }
            QPushButton:hover {
                background: #1a4373;
            }
            QPushButton:pressed {
                background: #102d4f;
            }
            """
        )

    def _build_ui(self) -> None:
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(16, 16, 16, 16)
        main_layout.setSpacing(14)

        top_card = QFrame()
        top_card.setObjectName("TopCard")
        top_layout = QHBoxLayout(top_card)
        top_layout.setContentsMargins(18, 18, 18, 18)
        top_layout.setSpacing(18)
        main_layout.addWidget(top_card)

        logo_label = QLabel()
        logo_path = Path(_resource_path("logo.png"))
        if logo_path.exists():
            pixmap = QPixmap(str(logo_path))
            if not pixmap.isNull():
                logo_label.setPixmap(
                    pixmap.scaled(150, 150, Qt.KeepAspectRatio, Qt.SmoothTransformation)
                )
                logo_label.setAlignment(Qt.AlignTop | Qt.AlignLeft)
            else:
                self._set_logo_fallback(logo_label)
        else:
            self._set_logo_fallback(logo_label)
        top_layout.addWidget(logo_label, 0, Qt.AlignTop)

        title_block = QVBoxLayout()
        title_block.setSpacing(8)
        top_layout.addLayout(title_block, 1)

        title = QLabel(f"Vibrato Scope {APP_VERSION}")
        title.setObjectName("TitleLabel")
        title.setWordWrap(True)
        title_block.addWidget(title)

        subtitle = QLabel("Automatic vibrato analysis for research, teaching, and voice study")
        subtitle.setObjectName("SubtitleLabel")
        subtitle.setWordWrap(True)
        title_block.addWidget(subtitle)
        title_block.addStretch(1)

        text_card = QFrame()
        text_card.setObjectName("Card")
        text_layout = QVBoxLayout(text_card)
        text_layout.setContentsMargins(14, 14, 14, 14)
        text_layout.setSpacing(10)
        main_layout.addWidget(text_card, 1)

        info_box = QTextEdit()
        info_box.setReadOnly(True)
        info_box.setText(SPLASH_TEXT)
        info_box.setFont(QFont("Calibri", 10))
        text_layout.addWidget(info_box, 1)

        button_row = QHBoxLayout()
        button_row.addStretch(1)
        continue_button = QPushButton("Continue")
        continue_button.clicked.connect(self.accept)
        continue_button.setDefault(True)
        button_row.addWidget(continue_button)
        main_layout.addLayout(button_row)

    def _set_logo_fallback(self, label: QLabel) -> None:
        label.setObjectName("LogoFallback")
        label.setText("VibratoScope")
        label.setAlignment(Qt.AlignCenter)
        label.setFixedSize(170, 170)

    def _center_on_screen(self) -> None:
        app = QApplication.instance()
        if app is None or app.primaryScreen() is None:
            return
        screen_geo = app.primaryScreen().availableGeometry()
        frame_geo = self.frameGeometry()
        frame_geo.moveCenter(screen_geo.center())
        self.move(frame_geo.topLeft())

class AppModeDialog(QDialog):
    """
    Dialog shown after the splash screen to select the application mode.

    Modes
    -----
    research:
        Full VibratoScope, with all analysis options and research/experimental layers.

    user:
        Simplified VibratoScope for singers, singing teachers, and clinicians.
        Analysis options are locked and only the basic vibrato outputs should be emphasized.
    """

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setWindowTitle("Select VibratoScope Mode")
        self.setModal(True)
        self.setFixedSize(820, 420)
        self.selected_mode = "user"

        self._apply_theme()
        self._build_ui()
        self._center_on_screen()

    def _apply_theme(self) -> None:
        self.setStyleSheet(
            """
            QDialog {
                background: #06111f;
                color: #e8f1ff;
            }
            QFrame#Card {
                background: #10233a;
                border: 1px solid #284c78;
                border-radius: 16px;
            }
            QLabel#TitleLabel {
                color: #ffffff;
                font-size: 24px;
                font-weight: 700;
            }
            QLabel#SubtitleLabel {
                color: #9ec7ff;
                font-size: 14px;
                font-weight: 600;
            }
            QLabel#ModeTitle {
                color: #ffffff;
                font-size: 17px;
                font-weight: 700;
            }
            QLabel#ModeText {
                color: #cfe3ff;
                font-size: 12px;
            }
            QPushButton {
                background: #14345a;
                color: #ffffff;
                border: 1px solid #2e6eb9;
                border-radius: 12px;
                padding: 10px 18px;
                font-size: 14px;
                font-weight: 700;
                min-height: 40px;
            }
            QPushButton:hover {
                background: #1a4373;
            }
            QPushButton#PrimaryButton {
                background: #0ea5e9;
                border: 1px solid #7dd3fc;
            }
            QPushButton#PrimaryButton:hover {
                background: #0284c7;
            }
            QPushButton#ResearchButton {
                background: #7c3aed;
                border: 1px solid #c4b5fd;
            }
            QPushButton#ResearchButton:hover {
                background: #6d28d9;
            }
            """
        )

    def _build_ui(self) -> None:
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(18, 18, 18, 18)
        main_layout.setSpacing(16)

        title = QLabel("Choose how you want to use VibratoScope")
        title.setObjectName("TitleLabel")
        title.setAlignment(Qt.AlignCenter)
        main_layout.addWidget(title)

        subtitle = QLabel(
            "You can open the complete research environment or a simplified mode for practical vibrato analysis."
        )
        subtitle.setObjectName("SubtitleLabel")
        subtitle.setWordWrap(True)
        subtitle.setAlignment(Qt.AlignCenter)
        main_layout.addWidget(subtitle)

        cards_row = QHBoxLayout()
        cards_row.setSpacing(16)
        main_layout.addLayout(cards_row, 1)

        # ------------------------------------------------------------
        # User mode card
        # ------------------------------------------------------------
        user_card = QFrame()
        user_card.setObjectName("Card")
        user_layout = QVBoxLayout(user_card)
        user_layout.setContentsMargins(18, 18, 18, 18)
        user_layout.setSpacing(10)

        user_title = QLabel("User Mode")
        user_title.setObjectName("ModeTitle")
        user_layout.addWidget(user_title)

        user_text = QLabel(
            "For singers, singing teachers, and clinicians.\n\n"
            "Uses preconfigured analysis settings and focuses on basic vibrato results:\n"
            "rate, extent, cycle information, and a simplified regularity index."
        )
        user_text.setObjectName("ModeText")
        user_text.setWordWrap(True)
        user_layout.addWidget(user_text, 1)

        user_button = QPushButton("Open User Mode")
        user_button.setObjectName("PrimaryButton")
        user_button.clicked.connect(lambda: self._select_mode("user"))
        user_layout.addWidget(user_button)

        cards_row.addWidget(user_card)

        # ------------------------------------------------------------
        # Research mode card
        # ------------------------------------------------------------
        research_card = QFrame()
        research_card.setObjectName("Card")
        research_layout = QVBoxLayout(research_card)
        research_layout.setContentsMargins(18, 18, 18, 18)
        research_layout.setSpacing(10)

        research_title = QLabel("Research Mode")
        research_title.setObjectName("ModeTitle")
        research_layout.addWidget(research_title)

        research_text = QLabel(
            "For full vibrato research.\n\n"
            "Enables the complete VibratoScope environment, including advanced options, "
            "nonlinear regularity, dynamics, profile analysis, modulation shape, "
            "and experimental source-filter AM/FM modules."
        )
        research_text.setObjectName("ModeText")
        research_text.setWordWrap(True)
        research_layout.addWidget(research_text, 1)

        research_button = QPushButton("Open Research Mode")
        research_button.setObjectName("ResearchButton")
        research_button.clicked.connect(lambda: self._select_mode("research"))
        research_layout.addWidget(research_button)

        cards_row.addWidget(research_card)

    def _select_mode(self, mode: str) -> None:
        mode = str(mode).strip().lower()
        if mode not in {"user", "research"}:
            mode = "user"
        self.selected_mode = mode
        self.accept()

    def _center_on_screen(self) -> None:
        app = QApplication.instance()
        if app is None or app.primaryScreen() is None:
            return
        screen_geo = app.primaryScreen().availableGeometry()
        frame_geo = self.frameGeometry()
        frame_geo.moveCenter(screen_geo.center())
        self.move(frame_geo.topLeft())

def show_splash(parent: QWidget | None = None) -> SplashDialog:
    """
    Show the Vibrato Scope splash/about dialog using PySide6.

    If no QApplication exists yet, a temporary one is created so the dialog
    can still be shown safely.
    """
    app = QApplication.instance()
    created_app = False

    if app is None:
        app = QApplication(sys.argv)
        created_app = True

    dialog = SplashDialog(parent)
    dialog.exec()

    if created_app:
        app.quit()

    return dialog

def choose_app_mode(parent: QWidget | None = None) -> str:
    """
    Show the application mode dialog and return either:
    - 'research'
    - 'user'

    If the dialog is closed without an explicit selection, User Mode is used
    as the safer default.
    """
    app = QApplication.instance()
    created_app = False

    if app is None:
        app = QApplication(sys.argv)
        created_app = True

    dialog = AppModeDialog(parent)
    result = dialog.exec()

    selected_mode = dialog.selected_mode if result == QDialog.Accepted else "user"

    if selected_mode not in {"research", "user"}:
        selected_mode = "user"

    if created_app:
        app.quit()

    return selected_mode