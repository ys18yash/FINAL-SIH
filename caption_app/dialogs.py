"""
UI Dialogs for the Caption App
"""

import os
from PyQt5.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QSpinBox, QFontComboBox, QComboBox, QColorDialog, QGroupBox,
    QFormLayout, QSlider, QCheckBox, QProgressBar, QScrollArea,
    QWidget, QFrame, QMessageBox
)
from PyQt5.QtCore import Qt, QThread, pyqtSignal, QPropertyAnimation, QEasingCurve, pyqtProperty
from PyQt5.QtGui import QColor, QFont, QPainter, QBrush

from .constants import TRANSLATION_LANGUAGES, VOSK_MODEL_CATALOG, LANGUAGES


class ToggleSwitch(QWidget):
    """Circular toggle button"""
    toggled = pyqtSignal(bool)
    
    def __init__(self, parent=None, checked=False):
        super().__init__(parent)
        self._checked = checked
        self.setFixedSize(28, 28)
        self.setCursor(Qt.PointingHandCursor)
    
    def isChecked(self):
        return self._checked
    
    def setChecked(self, checked):
        if self._checked != checked:
            self._checked = checked
            self.update()
    
    def mousePressEvent(self, event):
        self._checked = not self._checked
        self.update()
        self.toggled.emit(self._checked)
    
    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        
        # Circular button - pink when on, gray when off
        if self._checked:
            painter.setBrush(QBrush(QColor("#e91e8c")))  # Pink when on
        else:
            painter.setBrush(QBrush(QColor("#c4b5d0")))  # Gray when off
        painter.setPen(Qt.NoPen)
        painter.drawEllipse(0, 0, 28, 28)
        
        # White inner circle/checkmark indicator when checked
        if self._checked:
            painter.setBrush(QBrush(QColor("#ffffff")))
            painter.drawEllipse(8, 8, 12, 12)


class VoskModelDownloader(QThread):
    """Background thread to download Vosk models"""
    progress = pyqtSignal(int)  # 0-100
    finished = pyqtSignal(bool, str)  # success, message
    
    def __init__(self, language_code):
        super().__init__()
        self.language_code = language_code
        
    def run(self):
        import urllib.request
        import zipfile
        
        try:
            model_info = VOSK_MODEL_CATALOG.get(self.language_code)
            if not model_info:
                self.finished.emit(False, f"No model found for {self.language_code}")
                return
            
            model_name = model_info["name"]
            model_url = model_info["url"]
            
            models_dir = os.path.join(os.getcwd(), "models")
            os.makedirs(models_dir, exist_ok=True)
            
            model_path = os.path.join(models_dir, model_name)
            zip_path = os.path.join(models_dir, f"{model_name}.zip")
            
            # Check if already exists
            if os.path.exists(model_path):
                self.finished.emit(True, f"{model_name} already installed")
                return
            
            # Download with progress
            def progress_hook(block_num, block_size, total_size):
                if total_size > 0:
                    percent = min(100, int(block_num * block_size * 100 / total_size))
                    self.progress.emit(percent)
            
            urllib.request.urlretrieve(model_url, zip_path, reporthook=progress_hook)
            
            # Extract
            self.progress.emit(95)
            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                zip_ref.extractall(models_dir)
            
            # Cleanup zip
            os.remove(zip_path)
            
            self.progress.emit(100)
            self.finished.emit(True, f"{model_name} installed successfully!")
            
        except Exception as e:
            self.finished.emit(False, f"Error: {str(e)}")


class VoskModelManagerDialog(QDialog):
    """Dialog to manage Vosk offline STT models"""
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowFlags(self.windowFlags() & ~Qt.WindowContextHelpButtonHint)
        self.downloader = None
        self.download_buttons = {}
        self.progress_bars = {}
        self.status_labels = {}
        self.init_ui()
        
    def init_ui(self):
        self.setWindowTitle("Vosk Offline Models")
        self.setFixedWidth(500)
        self.setStyleSheet("""
            QDialog {
                background-color: #1e293b;
                color: #f8fafc;
            }
            QLabel {
                color: #94a3b8;
            }
            QLabel.title {
                font-size: 14px;
                font-weight: bold;
                color: #f8fafc;
            }
            QPushButton {
                background-color: #475569;
                color: white;
                border: none;
                border-radius: 4px;
                padding: 6px 12px;
            }
            QPushButton:hover {
                background-color: #64748b;
            }
            QPushButton:disabled {
                background-color: #334155;
                color: #64748b;
            }
            QPushButton.download {
                background-color: #6366f1;
            }
            QPushButton.download:hover {
                background-color: #818cf8;
            }
            QPushButton.installed {
                background-color: #22c55e;
            }
            QProgressBar {
                background-color: #334155;
                border: none;
                border-radius: 4px;
                height: 8px;
            }
            QProgressBar::chunk {
                background-color: #6366f1;
                border-radius: 4px;
            }
            QScrollArea {
                border: none;
                background-color: transparent;
            }
            QFrame.model-card {
                background-color: #334155;
                border-radius: 8px;
                padding: 10px;
            }
        """)
        
        layout = QVBoxLayout(self)
        layout.setSpacing(10)
        
        # Header
        header = QLabel("Manage Offline Speech Recognition Models")
        header.setProperty("class", "title")
        header.setStyleSheet("font-size: 16px; font-weight: bold; color: #f8fafc; margin-bottom: 10px;")
        layout.addWidget(header)
        
        info_label = QLabel("Download models to enable offline speech recognition for different languages.\nModels are downloaded once and stored locally.")
        info_label.setWordWrap(True)
        info_label.setStyleSheet("color: #94a3b8; margin-bottom: 10px;")
        layout.addWidget(info_label)
        
        # Scroll area for models
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        
        scroll_widget = QWidget()
        scroll_layout = QVBoxLayout(scroll_widget)
        scroll_layout.setSpacing(8)
        
        # Add model cards
        models_dir = os.path.join(os.getcwd(), "models")
        
        for lang_code, model_info in VOSK_MODEL_CATALOG.items():
            card = self._create_model_card(lang_code, model_info, models_dir)
            scroll_layout.addWidget(card)
        
        scroll_layout.addStretch()
        scroll.setWidget(scroll_widget)
        layout.addWidget(scroll)
        
        # Close button
        btn_layout = QHBoxLayout()
        btn_layout.addStretch()
        
        close_btn = QPushButton("Close")
        close_btn.clicked.connect(self.accept)
        btn_layout.addWidget(close_btn)
        
        layout.addLayout(btn_layout)
        
        self.setMinimumHeight(500)
        
    def _create_model_card(self, lang_code, model_info, models_dir):
        """Create a card widget for a model"""
        card = QFrame()
        card.setStyleSheet("""
            QFrame {
                background-color: #334155;
                border-radius: 8px;
                padding: 10px;
            }
        """)
        
        layout = QHBoxLayout(card)
        layout.setContentsMargins(12, 8, 12, 8)
        
        # Language info
        info_layout = QVBoxLayout()
        
        lang_name = LANGUAGES.get(lang_code, lang_code.upper())
        name_label = QLabel(f"{lang_name} ({lang_code})")
        name_label.setStyleSheet("font-weight: bold; color: #f8fafc; font-size: 13px;")
        info_layout.addWidget(name_label)
        
        desc_label = QLabel(model_info["description"])
        desc_label.setStyleSheet("color: #94a3b8; font-size: 11px;")
        info_layout.addWidget(desc_label)
        
        # Status label
        status_label = QLabel("")
        status_label.setStyleSheet("color: #94a3b8; font-size: 10px;")
        info_layout.addWidget(status_label)
        self.status_labels[lang_code] = status_label
        
        # Progress bar (hidden by default)
        progress = QProgressBar()
        progress.setRange(0, 100)
        progress.setValue(0)
        progress.setVisible(False)
        progress.setFixedHeight(6)
        info_layout.addWidget(progress)
        self.progress_bars[lang_code] = progress
        
        layout.addLayout(info_layout, stretch=1)
        
        # Check if installed
        model_path = os.path.join(models_dir, model_info["name"])
        is_installed = os.path.exists(model_path)
        
        # Download/Installed button
        btn = QPushButton("✓ Installed" if is_installed else "Download")
        btn.setFixedWidth(100)
        if is_installed:
            btn.setStyleSheet("""
                QPushButton {
                    background-color: #22c55e;
                    color: white;
                    border: none;
                    border-radius: 4px;
                    padding: 6px 12px;
                }
            """)
            btn.setEnabled(False)
        else:
            btn.setStyleSheet("""
                QPushButton {
                    background-color: #6366f1;
                    color: white;
                    border: none;
                    border-radius: 4px;
                    padding: 6px 12px;
                }
                QPushButton:hover {
                    background-color: #818cf8;
                }
                QPushButton:disabled {
                    background-color: #334155;
                    color: #64748b;
                }
            """)
            btn.clicked.connect(lambda checked, lc=lang_code: self._download_model(lc))
        
        self.download_buttons[lang_code] = btn
        layout.addWidget(btn)
        
        return card
    
    def _download_model(self, lang_code):
        """Start downloading a model"""
        if self.downloader and self.downloader.isRunning():
            QMessageBox.warning(self, "Download in Progress", 
                "Please wait for the current download to complete.")
            return
        
        # Disable all download buttons
        for btn in self.download_buttons.values():
            btn.setEnabled(False)
        
        # Show progress bar
        self.progress_bars[lang_code].setVisible(True)
        self.progress_bars[lang_code].setValue(0)
        self.status_labels[lang_code].setText("Downloading...")
        
        # Start download
        self.downloader = VoskModelDownloader(lang_code)
        self.downloader.progress.connect(lambda p, lc=lang_code: self._on_progress(lc, p))
        self.downloader.finished.connect(lambda s, m, lc=lang_code: self._on_finished(lc, s, m))
        self.downloader.start()
    
    def _on_progress(self, lang_code, percent):
        """Update progress bar"""
        self.progress_bars[lang_code].setValue(percent)
        self.status_labels[lang_code].setText(f"Downloading... {percent}%")
    
    def _on_finished(self, lang_code, success, message):
        """Handle download completion"""
        self.progress_bars[lang_code].setVisible(False)
        
        if success:
            self.status_labels[lang_code].setText("✓ Installed")
            self.status_labels[lang_code].setStyleSheet("color: #22c55e; font-size: 10px;")
            btn = self.download_buttons[lang_code]
            btn.setText("✓ Installed")
            btn.setStyleSheet("""
                QPushButton {
                    background-color: #22c55e;
                    color: white;
                    border: none;
                    border-radius: 4px;
                    padding: 6px 12px;
                }
            """)
        else:
            self.status_labels[lang_code].setText(f"❌ {message}")
            self.status_labels[lang_code].setStyleSheet("color: #ef4444; font-size: 10px;")
        
        # Re-enable other download buttons
        models_dir = os.path.join(os.getcwd(), "models")
        for lc, btn in self.download_buttons.items():
            model_info = VOSK_MODEL_CATALOG.get(lc)
            if model_info:
                model_path = os.path.join(models_dir, model_info["name"])
                if not os.path.exists(model_path):
                    btn.setEnabled(True)


class CaptionSettingsDialog(QDialog):
    """Settings dialog matching mobile app design"""
    
    # Theme colors
    DARK_THEME = {
        'bg': '#1a1040',
        'card': '#252052',
        'text': '#ffffff',
        'text_muted': '#a0a0c0',
        'accent': '#9333EA',
        'pink': '#e91e8c',
        'border': '#3d2a5c',
    }
    
    LIGHT_THEME = {
        'bg': '#ede9fe',
        'card': '#ffffff',
        'text': '#1a1040',
        'text_muted': '#6b6b8a',
        'accent': '#7c3aed',
        'pink': '#e91e8c',
        'border': '#d8b4fe',
    }
    
    def __init__(self, parent=None, settings=None, theme='dark'):
        super().__init__(parent)
        self.settings = settings or {}
        self.theme = theme
        self.colors = self.DARK_THEME if theme == 'dark' else self.LIGHT_THEME
        self.setWindowFlags(self.windowFlags() & ~Qt.WindowContextHelpButtonHint)
        self.init_ui()
        
    def init_ui(self):
        self.setWindowTitle("Settings")
        self.setFixedWidth(450)
        self.setMinimumHeight(500)
        
        c = self.colors
        
        self.setStyleSheet(f"""
            QDialog {{
                background-color: {c['bg']};
            }}
            QScrollArea {{
                background-color: {c['bg']};
                border: none;
            }}
            QWidget#scrollContent {{
                background-color: {c['bg']};
            }}
        """)
        
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)
        
        # Header with back arrow
        header = QWidget()
        header.setStyleSheet(f"background-color: {c['accent']};")
        header.setFixedHeight(50)
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(15, 0, 15, 0)
        
        back_btn = QPushButton("←")
        back_btn.setStyleSheet(f"""
            QPushButton {{
                background: transparent;
                color: white;
                font-size: 22px;
                font-weight: bold;
                border: none;
                padding: 5px 10px;
            }}
            QPushButton:hover {{ background-color: rgba(255,255,255,0.1); border-radius: 5px; }}
        """)
        back_btn.clicked.connect(self.reject)
        header_layout.addWidget(back_btn)
        
        title = QLabel("Settings")
        title.setStyleSheet("color: white; font-size: 20px; font-weight: bold;")
        header_layout.addWidget(title)
        header_layout.addStretch()
        
        main_layout.addWidget(header)
        
        # Scrollable content
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        
        content = QWidget()
        content.setObjectName("scrollContent")
        layout = QVBoxLayout(content)
        layout.setSpacing(16)
        layout.setContentsMargins(16, 16, 16, 16)
        
        # Card style for groups
        card_style = f"""
            QFrame {{
                background-color: {c['card']};
                border-radius: 16px;
                border: 1px solid {c['border']};
            }}
        """
        
        label_style = f"color: {c['text_muted']}; font-size: 13px; font-weight: 500;"
        value_style = f"""
            QComboBox {{
                background-color: {c['card']};
                color: {c['text']};
                border: 1px solid {c['border']};
                border-radius: 10px;
                padding: 12px 15px;
                font-size: 15px;
                min-height: 20px;
            }}
            QComboBox:focus {{ border-color: {c['accent']}; }}
            QComboBox::drop-down {{ border: none; width: 30px; }}
            QComboBox::down-arrow {{ image: none; border: none; }}
        """
        
        # === Caption Text Color Card ===
        color_card = QFrame()
        color_card.setStyleSheet(card_style)
        color_layout = QVBoxLayout(color_card)
        color_layout.setContentsMargins(20, 16, 20, 16)
        color_layout.setSpacing(12)
        
        color_label = QLabel("Choose caption text color")
        color_label.setStyleSheet(label_style)
        color_layout.addWidget(color_label)
        
        # Color circles row
        colors_row = QHBoxLayout()
        colors_row.setSpacing(15)
        self.color_buttons = []
        color_options = [('#ffffff', 'White'), ('#facc15', 'Yellow'), ('#06b6d4', 'Cyan'), ('#22c55e', 'Green')]
        current_color = self.settings.get('text_color', '#ffffff')
        
        for hex_color, name in color_options:
            btn = QPushButton()
            btn.setFixedSize(50, 50)
            selected = "3px solid #e91e8c" if hex_color.lower() == current_color.lower() else f"2px solid {c['border']}"
            btn.setStyleSheet(f"""
                QPushButton {{
                    background-color: {hex_color};
                    border: {selected};
                    border-radius: 25px;
                }}
                QPushButton:hover {{ border: 3px solid {c['pink']}; }}
            """)
            btn.setProperty('color', hex_color)
            btn.clicked.connect(lambda checked, b=btn: self._select_color(b))
            self.color_buttons.append(btn)
            colors_row.addWidget(btn)
        colors_row.addStretch()
        color_layout.addLayout(colors_row)
        
        layout.addWidget(color_card)
        
        # === Background Opacity Card ===
        opacity_card = QFrame()
        opacity_card.setStyleSheet(card_style)
        opacity_layout = QVBoxLayout(opacity_card)
        opacity_layout.setContentsMargins(20, 16, 20, 16)
        opacity_layout.setSpacing(8)
        
        opacity_header = QHBoxLayout()
        opacity_label = QLabel("Background Opacity")
        opacity_label.setStyleSheet(f"color: {c['text']}; font-size: 16px; font-weight: bold;")
        self.opacity_value = QLabel(f"{self.settings.get('bg_opacity', 80)}%")
        self.opacity_value.setStyleSheet(label_style)
        opacity_header.addWidget(opacity_label)
        opacity_header.addStretch()
        opacity_header.addWidget(self.opacity_value)
        opacity_layout.addLayout(opacity_header)
        
        self.bg_opacity_slider = QSlider(Qt.Horizontal)
        self.bg_opacity_slider.setRange(20, 100)
        self.bg_opacity_slider.setValue(self.settings.get('bg_opacity', 80))
        self.bg_opacity_slider.setStyleSheet(f"""
            QSlider::groove:horizontal {{
                background: {c['pink']};
                height: 6px;
                border-radius: 3px;
            }}
            QSlider::handle:horizontal {{
                background: {c['pink']};
                width: 20px;
                height: 20px;
                margin: -7px 0;
                border-radius: 10px;
                border: 3px solid white;
            }}
        """)
        self.bg_opacity_slider.valueChanged.connect(lambda v: self.opacity_value.setText(f"{v}%"))
        opacity_layout.addWidget(self.bg_opacity_slider)
        
        layout.addWidget(opacity_card)
        
        # === Preview Card ===
        preview_card = QFrame()
        preview_card.setStyleSheet(card_style)
        preview_layout = QVBoxLayout(preview_card)
        preview_layout.setContentsMargins(20, 16, 20, 16)
        preview_layout.setSpacing(12)
        
        preview_label = QLabel("Preview")
        preview_label.setStyleSheet(f"color: {c['text']}; font-size: 16px; font-weight: bold;")
        preview_layout.addWidget(preview_label)
        
        self.preview_box = QLabel("This is how your captions will look")
        self.preview_box.setAlignment(Qt.AlignCenter)
        self.preview_box.setStyleSheet(f"""
            background-color: #1a1040;
            color: white;
            font-size: 16px;
            padding: 20px;
            border-radius: 12px;
            border: 2px solid {c['pink']};
        """)
        self.preview_box.setMinimumHeight(60)
        preview_layout.addWidget(self.preview_box)
        
        layout.addWidget(preview_card)
        
        # === Language Card ===
        lang_card = QFrame()
        lang_card.setStyleSheet(card_style)
        lang_layout = QVBoxLayout(lang_card)
        lang_layout.setContentsMargins(20, 16, 20, 16)
        lang_layout.setSpacing(12)
        
        lang_title = QLabel("Language")
        lang_title.setStyleSheet(f"color: {c['text']}; font-size: 18px; font-weight: bold;")
        lang_layout.addWidget(lang_title)
        
        # Translate To toggle row
        translate_row = QHBoxLayout()
        translate_label = QLabel("Translate To")
        translate_label.setStyleSheet(f"color: {c['accent']}; font-size: 14px; font-weight: 500;")
        self.translate_toggle = ToggleSwitch(checked=self.settings.get('dual_captioning_enabled', False))
        self.translate_toggle.toggled.connect(self._on_translate_toggled)
        translate_row.addWidget(translate_label)
        translate_row.addStretch()
        translate_row.addWidget(self.translate_toggle)
        lang_layout.addLayout(translate_row)
        
        # Language dropdown
        self.lang_combo = QComboBox()
        self.lang_combo.setStyleSheet(value_style)
        for code, name in TRANSLATION_LANGUAGES.items():
            self.lang_combo.addItem(name, code)
        current_lang = self.settings.get('translation_target_lang_2', 'hi')
        idx = self.lang_combo.findData(current_lang)
        if idx >= 0:
            self.lang_combo.setCurrentIndex(idx)
        self.lang_combo.setEnabled(self.translate_toggle.isChecked())
        lang_layout.addWidget(self.lang_combo)
        
        # Show Original Text toggle
        orig_row = QHBoxLayout()
        orig_label = QLabel("Show Original Text")
        orig_label.setStyleSheet(f"color: {c['accent']}; font-size: 14px; font-weight: 500;")
        self.show_original_toggle = ToggleSwitch(checked=True)
        orig_row.addWidget(orig_label)
        orig_row.addStretch()
        orig_row.addWidget(self.show_original_toggle)
        lang_layout.addLayout(orig_row)
        
        layout.addWidget(lang_card)
        
        # === About Card ===
        about_card = QFrame()
        about_card.setStyleSheet(card_style)
        about_layout = QVBoxLayout(about_card)
        about_layout.setContentsMargins(20, 16, 20, 16)
        about_layout.setSpacing(4)
        
        about_title = QLabel("About")
        about_title.setStyleSheet(f"color: {c['accent']}; font-size: 14px; font-weight: 500;")
        about_layout.addWidget(about_title)
        
        app_name = QLabel("AnuvadAI")
        app_name.setStyleSheet(f"color: {c['text']}; font-size: 18px; font-weight: bold;")
        about_layout.addWidget(app_name)
        
        version = QLabel("Version 1.0")
        version.setStyleSheet(label_style)
        about_layout.addWidget(version)
        
        desc = QLabel("Real-time speech recognition and translation with 22 language support")
        desc.setStyleSheet(f"color: {c['text_muted']}; font-size: 13px;")
        desc.setWordWrap(True)
        about_layout.addWidget(desc)
        
        layout.addWidget(about_card)
        
        layout.addStretch()
        
        scroll.setWidget(content)
        main_layout.addWidget(scroll)
    
    def _select_color(self, btn):
        """Handle color button selection"""
        for b in self.color_buttons:
            color = b.property('color')
            c = self.colors
            if b == btn:
                b.setStyleSheet(f"""
                    QPushButton {{
                        background-color: {color};
                        border: 3px solid #e91e8c;
                        border-radius: 25px;
                    }}
                """)
            else:
                b.setStyleSheet(f"""
                    QPushButton {{
                        background-color: {color};
                        border: 2px solid {c['border']};
                        border-radius: 25px;
                    }}
                    QPushButton:hover {{ border: 3px solid {c['pink']}; }}
                """)
        # Update preview
        self.preview_box.setStyleSheet(f"""
            background-color: #1a1040;
            color: {btn.property('color')};
            font-size: 16px;
            padding: 20px;
            border-radius: 12px;
            border: 2px solid {self.colors['pink']};
        """)
    
    def _on_translate_toggled(self, checked):
        self.lang_combo.setEnabled(checked)
    
    def _get_selected_color(self):
        for btn in self.color_buttons:
            style = btn.styleSheet()
            if '#e91e8c' in style:
                return btn.property('color')
        return '#ffffff'
    
    def get_settings(self):
        return {
            'caption_mode': self.settings.get('caption_mode', 'multi'),
            'dual_captioning_enabled': self.translate_toggle.isChecked(),
            'translation_target_lang_2': self.lang_combo.currentData(),
            'font_family': self.settings.get('font_family', 'Segoe UI'),
            'font_size': self.settings.get('font_size', 18),
            'font_weight': self.settings.get('font_weight', 'Normal'),
            'text_color': self._get_selected_color(),
            'text_opacity': self.settings.get('text_opacity', 100),
            'bg_color': self.settings.get('bg_color', '#1e293b'),
            'bg_opacity': self.bg_opacity_slider.value(),
            'border_color': self.settings.get('border_color', '#9333EA'),
            'border_width': self.settings.get('border_width', 2),
        }
