from dataclasses import replace
from pathlib import Path
from typing import Dict, Optional, Callable
from PySide6.QtWidgets import QApplication
from PySide6.QtGui import QColor, QFontDatabase, QPalette
from PySide6.QtCore import QObject, Signal

from ..styles.theme import THEMES, Theme, use
from ..styles.style_sheet import StyleSheet


FONTS = Path(__file__).parents[2] / "assets" / "fonts"


class ThemeManager(QObject):
    """Manages application themes"""
    
    theme_changed = Signal(str)  # theme_name
    
    def __init__(self, app: QApplication, font_size: Optional[int] = None):
        super().__init__()
        self.app = app
        self.font_size = font_size       # None = each theme's own
        for font in sorted(FONTS.glob("*.ttf")):
            QFontDatabase.addApplicationFont(str(font))         # (the same file twice is one font)
        self.themes: Dict[str, Theme] = {t.name: t() for t in THEMES}
        self.current_theme: str = 'light'
        self.style_sheet = StyleSheet()
        self.theme_observers: Dict[str, list] = {}
        self._by_day = 'light'           # what the Theme button returns to from a dark theme
        self._applied = False            # nothing is styled until the first set_theme, even if it names the initial theme
    
    def set_theme(self, theme_name: str) -> bool:
        """Set active theme"""
        if theme_name not in self.themes:
            return False
        
        if theme_name == self.current_theme and self._applied:
            return True  # No change needed
        
        self.current_theme = theme_name
        self._applied = True
        theme = self.get_current_theme()
        if not theme.dark:
            self._by_day = theme_name
        
        # Apply theme
        use(theme)
        self._apply_palette(theme)
        self._apply_style_sheet(theme)
        
        # Notify observers
        self.theme_changed.emit(theme_name)
        self._notify_observers(theme_name)
        
        return True
    
    def _apply_palette(self, theme: Theme):
        """Apply color palette"""
        palette = QPalette()
        
        # Set colors based on theme
        palette.setColor(QPalette.Window, QColor(theme.background_primary))
        palette.setColor(QPalette.WindowText, QColor(theme.text_primary))
        palette.setColor(QPalette.Base, QColor(theme.background_secondary))
        palette.setColor(QPalette.AlternateBase, QColor(theme.background_tertiary))
        palette.setColor(QPalette.ToolTipBase, QColor(theme.background_primary))
        palette.setColor(QPalette.ToolTipText, QColor(theme.text_primary))
        palette.setColor(QPalette.Text, QColor(theme.text_primary))
        palette.setColor(QPalette.Button, QColor(theme.accent_primary))
        palette.setColor(QPalette.ButtonText, QColor(theme.text_on_accent))
        palette.setColor(QPalette.BrightText, QColor(theme.accent_secondary))
        palette.setColor(QPalette.Link, QColor(theme.ribbon))         # links to passages, and "read to here"
        palette.setColor(QPalette.Highlight, QColor(theme.accent_primary))
        palette.setColor(QPalette.HighlightedText, QColor(theme.text_on_accent))
        
        self.app.setPalette(palette)
    
    def _apply_style_sheet(self, theme: Theme):
        """Apply style sheet"""
        css = self.style_sheet.generate(theme)
        self.app.setStyleSheet(css)
    
    def register_observer(self, widget_id: str, callback: Callable[[str], None]):
        """Register observer for theme changes"""
        if widget_id not in self.theme_observers:
            self.theme_observers[widget_id] = []
        self.theme_observers[widget_id].append(callback)
    
    def _notify_observers(self, theme_name: str):
        """Notify all observers of theme change"""
        for callbacks in self.theme_observers.values():
            for callback in callbacks:
                try:
                    callback(theme_name)
                except Exception as e:
                    print(f"Error notifying observer: {e}")
    
    def get_current_theme(self) -> Theme:
        """Get current theme object"""
        theme = self.themes[self.current_theme]
        return replace(theme, font_size=self.font_size) if self.font_size else theme

    def set_font_size(self, points: int) -> None:
        """Every text of the app, now and with each theme chosen later."""
        if points != self.font_size:
            self.font_size, self._applied = points, False
            self.set_theme(self.current_theme)

    def get_theme_names(self) -> list:
        """Get list of available theme names"""
        return list(self.themes.keys())
    
    def add_theme(self, name: str, theme: Theme):
        """Add a new theme"""
        self.themes[name] = theme
    

    def toggle_theme(self):
        """Between the night and the light theme used last"""
        self.set_theme(self._by_day if self.get_current_theme().dark else 'dark')

    def remove_theme(self, name: str) -> bool:
        """Remove a theme"""
        if name in self.themes and name != self.current_theme:
            del self.themes[name]
            return True
        return False
