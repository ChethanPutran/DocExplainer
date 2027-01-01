from pathlib import Path
from typing import Dict
from .theme import Theme


ICONS = (Path(__file__).parents[2] / "assets" / "icons").as_posix()


class StyleSheet:
    """Generates the application QSS from a theme: flat surfaces, one accent colour, and a ribbon colour that only says how far the reader has read."""

    def __init__(self):
        self.cache: Dict[int, str] = {}

    def generate(self, theme: Theme) -> str:
        key = (theme.name, theme.font_size, theme.background_primary, theme.accent_primary)
        if key in self.cache:
            return self.cache[key]
        t, r = theme, theme.radius
        line, tick = ("pale", "ink") if theme.dark else ("ink", "pale")          # drawings for the pieces that Qt paints itself
        css = f"""
        * {{ font-family: {t.font_family}; font-size: {t.font_size}pt; }}
        QWidget {{ color: {t.text_primary}; }}
        QMainWindow, QDialog {{ background-color: {t.background_primary}; }}
        QLabel {{ background: transparent; }}
        QToolTip {{ background-color: {t.background_secondary}; color: {t.text_primary};
                   border: 1px solid {t.border_color}; padding: 4px 8px; border-radius: 4px; }}

        /* Toolbar */
        QToolBar {{ background-color: {t.background_tertiary}; border: none;
                   border-bottom: 1px solid {t.border_color}; padding: 5px 8px; spacing: 4px; }}
        QToolBar::separator {{ background: {t.border_color}; width: 1px; margin: 5px 6px; }}
        QToolBar QToolButton {{ background: transparent; color: {t.text_primary}; border: 1px solid transparent;
                               border-radius: {r}px; padding: 6px 11px; }}
        QToolBar QToolButton:hover {{ background-color: {t.hover}; }}
        QToolBar QToolButton:pressed {{ background-color: {t.background_tertiary}; }}
        QToolBar QToolButton:checked {{ background-color: {t.accent_soft}; color: {t.accent_primary}; }}
        QToolBar QToolButton:disabled {{ color: {t.text_disabled}; }}
        QToolBar QToolButton::menu-indicator {{ subcontrol-origin: padding; subcontrol-position: center right;
                                               right: 4px; width: 8px; }}
        QToolButton[popupMode="2"] {{ padding-right: 18px; }}
        QToolBar QToolButton[popupMode="1"] {{ padding-right: 24px; }}
        QToolButton::menu-button {{ border: none; width: 18px; }}
        QToolButton::menu-arrow, QToolButton::menu-indicator {{ image: url("{ICONS}/chevron_{line}.svg"); width: 9px; height: 9px; }}
        QToolButton#more::menu-indicator {{ image: none; width: 0; }}
        QToolBar#rail {{ border-bottom: none; border-right: 1px solid {t.border_color}; padding: 6px 4px; spacing: 2px; }}
        QToolBar#rail QToolButton {{ min-width: 58px; padding: 6px 4px; }}

        /* Document tabs */
        QTabWidget::pane {{ border: none; border-top: 1px solid {t.border_color}; background: {t.background_primary}; }}
        QTabBar {{ background: transparent; qproperty-drawBase: 0; }}
        QTabBar::tab {{ background: transparent; color: {t.text_primary}; padding: 8px 14px; margin: 3px 2px 3px 0;
                       border: none; border-radius: {r}px; }}
        QTabBar::close-button {{ image: url("{ICONS}/close_{line}.svg"); width: 12px; height: 12px; border-radius: 3px; padding: 2px; }}
        QTabBar::close-button:hover {{ background: {t.border_color}; }}
        QTabBar::tab:hover:!selected {{ background-color: {t.hover}; }}
        QTabBar::tab:selected {{ color: {t.accent_primary}; background-color: {t.accent_soft}; font-weight: 600; }}

        /* Dock (the tutor sidebar) */
        QDockWidget {{ font-weight: 600; titlebar-close-icon: none; }}
        QDockWidget::title {{ background-color: {t.background_primary}; color: {t.text_primary};
                             padding: 9px 12px; text-align: left; border-bottom: 1px solid {t.border_color}; }}
        QMainWindow::separator {{ background: {t.border_color}; width: 1px; height: 1px; }}
        QSplitter::handle {{ background: {t.border_color}; }}
        QSplitter::handle:hover {{ background: {t.accent_primary}; }}

        /* Buttons: primary (filled) for every QPushButton; flat variant via property flat="true" */
        QPushButton {{ background-color: {t.accent_primary}; color: {t.text_on_accent}; border: 1px solid transparent;
                      padding: 7px 16px; border-radius: {r}px; font-weight: 600; }}
        QPushButton:hover {{ background-color: {t.accent_secondary}; }}
        QPushButton:pressed {{ background-color: {t.accent_tertiary}; }}
        QPushButton:focus {{ border: 1px solid {t.accent_soft}; }}
        QPushButton:disabled {{ background-color: {t.background_tertiary}; color: {t.text_disabled}; }}
        QPushButton:flat, QPushButton[flat="true"] {{ background: {t.background_secondary}; color: {t.text_primary};
                      border: 1px solid {t.border_color}; font-weight: 500; }}
        QPushButton:flat:hover, QPushButton[flat="true"]:hover {{ background-color: {t.hover}; }}
        QPushButton[flat="true"]:disabled {{ color: {t.text_disabled}; }}
        QPushButton[quiet="true"], QPushButton[quiet="true"]:disabled {{ background: transparent; border-color: transparent; }}
        QPushButton[quiet="true"]:hover {{ background-color: {t.hover}; }}
        QPushButton[passage="true"] {{ background: {t.ribbon_soft}; color: {t.ribbon}; border: 1px solid transparent; border-radius: 3px;
                      padding: 1px 6px; font-weight: 600; }}
        QPushButton[passage="true"]:hover, QPushButton[passage="true"]:focus {{ border-color: {t.ribbon}; }}
        QDialogButtonBox QPushButton, QMessageBox QPushButton {{ min-width: 72px; }}
        QDialogButtonBox QPushButton:!default {{ background: {t.background_secondary}; color: {t.text_primary}; border: 1px solid {t.border_color}; }}
        QDialogButtonBox QPushButton:!default:hover {{ background-color: {t.hover}; }}
        QToolButton {{ background: transparent; border: 1px solid transparent; border-radius: {r}px; padding: 4px 8px; }}
        QToolButton:hover {{ background-color: {t.hover}; }}
        QToolButton:checked {{ background-color: {t.accent_soft}; color: {t.accent_primary}; }}
        QToolButton:disabled {{ color: {t.text_disabled}; }}

        /* The conversation and the notes */
        QLabel[muted="true"] {{ color: {t.text_secondary}; }}
        QLabel[tone="good"] {{ color: {t.success}; }}
        QLabel[tone="warn"] {{ color: {t.warning}; }}
        QLabel[tone="bad"], QLabel#panelError {{ color: {t.error}; }}
        MessageBubble {{ background: {t.background_primary}; border: 1px solid transparent; border-radius: 8px; }}
        MessageBubble[speaker="user"] {{ background: {t.accent_soft}; border-color: transparent; }}
        QPushButton#followUp {{ background: {t.background_primary}; color: {t.text_primary}; border: 1px solid {t.border_color};
                               padding: 6px 8px; text-align: left; font-weight: 500; }}
        QPushButton#followUp:hover {{ background: {t.hover}; border-color: {t.accent_primary}; }}
        QLabel#reviewSource {{ color: {t.text_secondary}; font-size: 9pt; }}
        QLabel#lockedPage {{ background: {t.background_tertiary}; color: {t.text_secondary}; }}
        QLabel#aboutMark {{ background: {t.accent_primary}; border-radius: 6px; }}
        QLabel#reviewQuestion {{ font-size: {t.font_size + 7}pt; font-weight: 700; }}
        QPushButton#option {{ background: {t.background_secondary}; border: 2px solid {t.border_color}; border-radius: {r}px; padding: 0; font-weight: 400; }}
        QPushButton#option:hover:enabled {{ background: {t.hover}; }}
        QPushButton#option:checked, QPushButton#option[right="true"] {{ background: {t.accent_soft}; border-color: {t.accent_primary}; }}
        QPushButton#option[wrong="true"] {{ background: {t.warning_soft}; border-color: {t.warning}; }}
        QFrame#regionCard {{ background: {t.background_secondary}; border: 1px solid {t.border_color}; border-radius: 8px; }}
        QToolButton#saveReply {{ border: none; color: {t.text_secondary}; font-size: 8pt; }}
        QToolButton#copyMessage {{ border: none; background: transparent; padding: 1px; }}
        QToolButton#copyMessage:hover {{ background: {t.hover}; border-radius: 4px; }}
        QFrame#noteCard[found="true"], QFrame[speaker][found="true"] {{ border: 2px solid {t.accent_primary}; }}
        QFrame#noteCard {{ background: {t.background_secondary}; border: 1px solid {t.border_color}; border-radius: 4px; }}

        /* A place, or a larger window: a band with its name, then the page */
        QDialog[page="true"] {{ background: {t.background_tertiary}; }}
        QFrame#pageBody, QTabWidget#pageTabs::pane {{ background: {t.background_primary}; border: none; border-top: 1px solid {t.border_color}; }}
        QTabWidget#pageTabs QTabBar::tab {{ margin: 0 4px 8px 0; padding: 8px 14px; }}
        QTabWidget#pageTabs::tab-bar {{ left: 28px; }}
        QLabel#pageTitle {{ font-size: {t.font_size + 9}pt; font-weight: 700; }}
        QLabel#bigTitle {{ font-size: {t.font_size + 6}pt; font-weight: 700; }}
        QLabel#fieldTitle {{ font-weight: 600; }}
        QFrame#rule {{ background: {t.border_color}; border: none; }}
        QFrame#actionBar {{ background: {t.background_secondary}; border: 1px solid {t.border_color}; border-radius: 4px; }}

        QFrame#message {{ background: {t.accent_soft}; border: none; border-radius: 4px; margin-bottom: 8px; }}
        QLabel#unsure {{ background: {t.warning_soft}; color: {t.warning}; border-radius: 3px; padding: 2px 8px; font-weight: 600; }}
        QPlainTextEdit#field {{ border: 1px solid {t.border_color}; border-radius: {r}px; }}
        QFrame#sheet {{ background: {t.background_secondary}; border: 1px solid {t.border_color}; }}
        QFrame#sheet QTextBrowser, QFrame#sheet QPlainTextEdit {{ font-size: {t.font_size + 2}pt; padding: 0; }}
        QListWidget#plainList {{ background: transparent; border: none; }}
        QListWidget#plainList::item {{ border-radius: 4px; padding: 9px 12px; }}

        /* While no document is open */
        QFrame#dropArea {{ background: {t.background_secondary}; border: 2px dashed {t.border_color}; border-radius: 10px; }}
        QLabel#welcomeTitle {{ font-size: {t.font_size + 8}pt; font-weight: 700; }}
        QLabel#sectionTitle {{ font-size: {t.font_size + 2}pt; font-weight: 600; }}
        QPushButton#resume {{ text-align: left; padding: 0; font-weight: 400; }}

        /* The question and what goes with it */
        QFrame#composer {{ background: {t.background_secondary}; border: 1px solid {t.text_secondary}; border-radius: 8px; }}
        QFrame#composer QPlainTextEdit {{ background: transparent; padding: 2px; }}
        QFrame#composer QComboBox {{ background: transparent; border: 1px solid transparent; padding: 4px 4px 4px 6px; font-weight: 600; }}
        QFrame#composer QComboBox:hover {{ background: {t.hover}; }}
        QFrame#composer QComboBox:focus {{ border-color: {t.accent_primary}; }}

        /* What was just deleted, with Undo */
        QFrame#webPackBar {{ background: {t.background_secondary}; border-bottom: 1px solid {t.border_color}; }}
        QLabel#connectNote {{ background: {t.accent_soft}; border-left: 3px solid {t.accent_primary}; padding: 8px; font-weight: 600; }}
        QFrame#undoBar {{ background: {t.background_secondary}; border: 1px solid {t.border_color}; border-radius: {r}px; }}

        /* The tour of the app */
        QFrame#tourRing {{ background: transparent; border: 3px solid {t.accent_primary}; border-radius: 8px; }}
        QFrame#tourCard {{ background: {t.background_secondary}; border: 1px solid {t.border_color}; border-radius: 10px; }}
        QLabel#tourTitle {{ font-size: 13pt; font-weight: 600; }}
        QLabel#tourTitle[screen="true"] {{ font-size: 18pt; }}

        /* A note on the page, being written */
        QFrame#termWindow {{ background: {t.background_secondary}; border: 1px solid {t.border_color}; }}
        QFrame#noteWindow {{ background: {t.background_secondary}; border: 1px solid {t.border_color};
                            border-top: 3px solid {t.warning}; border-radius: {r}px; }}
        QFrame#noteWindow QPlainTextEdit {{ padding: 4px 8px; }}

        /* Inputs */
        QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QTextEdit, QPlainTextEdit, QTextBrowser {{
            background-color: {t.background_secondary}; color: {t.text_primary}; border: 1px solid {t.border_color};
            border-radius: {r}px; padding: 6px 9px; selection-background-color: {t.accent_primary};
            selection-color: {t.text_on_accent}; }}
        QTextEdit, QPlainTextEdit, QTextBrowser {{ border-radius: 0; border: none; padding: 10px; }}
        QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {{ border: 1px solid {t.accent_primary}; }}
        QLineEdit:disabled, QSpinBox:disabled, QComboBox:disabled {{ color: {t.text_disabled}; background: {t.background_tertiary}; }}
        QComboBox::drop-down {{ border: none; width: 22px; }}
        QComboBox::down-arrow {{ image: url("{ICONS}/chevron_{line}.svg"); width: 11px; height: 11px; }}
        QComboBox QAbstractItemView {{ background: {t.background_secondary}; border: 1px solid {t.border_color};
                                      selection-background-color: {t.accent_soft}; selection-color: {t.text_primary};
                                      outline: none; padding: 4px; }}
        QSpinBox::up-button, QSpinBox::down-button, QDoubleSpinBox::up-button, QDoubleSpinBox::down-button {{
            border: none; width: 16px; background: transparent; }}

        QCheckBox, QRadioButton {{ spacing: 8px; background: transparent; }}
        QCheckBox::indicator, QRadioButton::indicator, QAbstractItemView::indicator {{ width: 16px; height: 16px; border: 1px solid {t.text_secondary};
                                                        background: {t.background_secondary}; }}
        QCheckBox::indicator, QAbstractItemView::indicator {{ border-radius: 4px; }}
        QRadioButton::indicator {{ border-radius: 9px; }}
        QCheckBox::indicator:checked, QRadioButton::indicator:checked, QAbstractItemView::indicator:checked {{ background: {t.accent_primary}; border-color: {t.accent_primary}; }}
        QAbstractItemView::indicator:indeterminate {{ border-color: {t.accent_primary}; background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
            stop:0.34 {t.background_secondary}, stop:0.35 {t.accent_primary}, stop:0.65 {t.accent_primary}, stop:0.66 {t.background_secondary}); }}
        QCheckBox::indicator:checked, QAbstractItemView::indicator:checked {{ image: url("{ICONS}/tick_{tick}.svg"); }}
        QCheckBox::indicator:hover, QRadioButton::indicator:hover {{ border-color: {t.accent_primary}; }}

        QGroupBox {{ border: 1px solid {t.border_color}; border-radius: {r}px; margin-top: 12px; padding: 12px 8px 8px 8px; }}
        QGroupBox::title {{ subcontrol-origin: margin; left: 10px; padding: 0 5px; color: {t.text_secondary}; font-weight: 600; }}

        /* Tables and lists */
        QTableView, QTableWidget, QListView, QListWidget, QTreeView, QTreeWidget {{
            background-color: {t.background_secondary}; alternate-background-color: {t.background_primary};
            border: 1px solid {t.border_color}; border-radius: {r}px; gridline-color: transparent; outline: none;
            selection-background-color: {t.accent_soft}; selection-color: {t.text_primary}; }}
        QTableView::item, QListView::item, QTreeView::item {{ padding: 6px 8px; border: none; }}
        QTableView[rows="true"] {{ alternate-background-color: {t.background_secondary}; border-radius: 4px; }}
        QTableView[rows="true"]::item {{ padding: 11px 9px; border-bottom: 1px solid {t.border_color}; }}
        QTableView[rows="true"] QHeaderView::section {{ background: {t.background_secondary}; padding: 9px 12px; }}
        QListWidget#searchHits::item {{ padding: 0; }}      /* its rows are labels, with a margin of their own */
        QTableView::item:selected, QListView::item:selected, QTreeView::item:selected {{
            background-color: {t.accent_soft}; color: {t.text_primary}; }}
        QTableView::item:hover, QListView::item:hover {{ background-color: {t.hover}; }}
        QHeaderView {{ background: transparent; }}
        QHeaderView::section {{ text-align: left; background-color: {t.background_primary}; color: {t.text_secondary}; font-weight: 600;
                               padding: 8px 10px; border: none; border-bottom: 1px solid {t.border_color}; }}
        QTableCornerButton::section {{ background: {t.background_primary}; border: none; }}

        /* Scroll bars: slim */
        QScrollArea {{ border: none; background: transparent; }}
        QScrollBar:vertical {{ background: transparent; width: 11px; margin: 2px; }}
        QScrollBar:horizontal {{ background: transparent; height: 11px; margin: 2px; }}
        QScrollBar::handle:vertical {{ background: {t.border_color}; border-radius: 4px; min-height: 28px; }}
        QScrollBar::handle:horizontal {{ background: {t.border_color}; border-radius: 4px; min-width: 28px; }}
        QScrollBar::handle:hover {{ background: {t.text_disabled}; }}
        QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
        QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}

        /* Menus */
        QMenuBar {{ background: {t.background_primary}; border-bottom: 1px solid {t.border_color}; }}
        QMenuBar::item {{ padding: 6px 12px; background: transparent; border-radius: 4px; }}
        QMenuBar::item:selected {{ background: {t.hover}; }}
        QMenu {{ background-color: {t.background_secondary}; border: 1px solid {t.border_color}; border-radius: {r}px; padding: 5px; }}
        QMenu::item {{ padding: 7px 22px 7px 14px; border-radius: 4px; }}
        QMenu::item:selected {{ background-color: {t.accent_soft}; color: {t.text_primary}; }}
        QMenu::item:disabled {{ color: {t.text_disabled}; }}
        QMenu::separator {{ height: 1px; background: {t.border_color}; margin: 5px 8px; }}

        /* Progress */
        QProgressBar {{ background: {t.background_tertiary}; border: none; border-radius: 4px; height: 8px;
                       text-align: center; color: transparent; }}
        QProgressBar::chunk {{ background: {t.accent_primary}; border-radius: 4px; }}

        /* Status bar */
        QStatusBar {{ background: {t.background_primary}; color: {t.text_secondary}; border-top: 1px solid {t.border_color}; }}
        QStatusBar::item {{ border: none; }}
        QMessageBox {{ background: {t.background_primary}; }}
        """
        css = "\n".join(line[8:] if line.startswith("        ") else line for line in css.splitlines())
        self.cache[key] = css
        return css

    def clear_cache(self):
        self.cache.clear()
