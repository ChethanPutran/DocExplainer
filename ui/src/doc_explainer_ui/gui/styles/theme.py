from dataclasses import dataclass


@dataclass
class Theme:
    """Base theme class"""
    name: str = "base"
    
    # Background colors
    background_primary: str = "#ffffff"
    background_secondary: str = "#f5f5f5"
    background_tertiary: str = "#e9ecef"
    
    # Text colors
    text_primary: str = "#212529"
    text_secondary: str = "#6c757d"
    text_disabled: str = "#adb5bd"
    text_on_accent: str = "#ffffff"
    
    # Accent colors
    accent_primary: str = "#007bff"
    accent_secondary: str = "#0056b3"
    accent_tertiary: str = "#003d80"
    
    # Status colors
    success: str = "#28a745"
    warning: str = "#ffc107"
    error: str = "#dc3545"
    info: str = "#17a2b8"
    
    # Border colors
    border_color: str = "#dee2e6"
    
    # Shadow
    shadow_color: str = "rgba(0,0,0,0.1)"

    # Added for the refined look (all optional: older code ignores them)
    label: str = ""                       # what the reader sees in Settings and in the Theme menu
    dark: bool = False
    ribbon: str = "#b0234a"               # how far the reader has read; used for nothing else
    ribbon_soft: str = "#f6dee5"          # links to a passage
    warning_soft: str = "#f9e6c3"         # ground of a small box that asks for attention
    accent_soft: str = "#e3e9ff"          # light tint of the accent: selections, hovers, checked toolbar buttons
    hover: str = "#eceff4"                # neutral hover background
    font_family: str = '"Atkinson Hyperlegible Next", "Inter", "Segoe UI", "Noto Sans", "Helvetica Neue", "DejaVu Sans", sans-serif'
    font_size: int = 10                   # points
    radius: int = 6                       # px


@dataclass
class LightTheme(Theme):
    """Cloth: green book cloth and a crimson ribbon."""
    name: str = "light"
    label: str = "Cloth"
    background_primary: str = "#f3f6f5"
    background_secondary: str = "#ffffff"
    background_tertiary: str = "#dfe6e4"
    text_primary: str = "#15262a"
    text_secondary: str = "#4a5e62"
    text_disabled: str = "#7f9094"
    accent_primary: str = "#12564c"
    accent_secondary: str = "#0d443c"
    accent_tertiary: str = "#09332d"
    text_on_accent: str = "#ffffff"
    accent_soft: str = "#d3e6e0"
    hover: str = "#e6edeb"
    border_color: str = "#c6d1ce"
    success: str = "#1b6e4a"
    warning: str = "#7a4b00"
    error: str = "#a8232f"
    info: str = "#1d5f86"
    ribbon: str = "#b0234a"
    ribbon_soft: str = "#f6dee5"


@dataclass
class HarbourTheme(Theme):
    """Harbour: cool blue and an orange ribbon."""
    name: str = "harbour"
    label: str = "Harbour"
    background_primary: str = "#f1f5fa"
    background_secondary: str = "#ffffff"
    background_tertiary: str = "#d9e2ee"
    text_primary: str = "#14213a"
    text_secondary: str = "#475874"
    text_disabled: str = "#8291a8"
    accent_primary: str = "#1d4a86"
    accent_secondary: str = "#163a6b"
    accent_tertiary: str = "#102b50"
    text_on_accent: str = "#ffffff"
    accent_soft: str = "#cfdff4"
    hover: str = "#e4ecf6"
    border_color: str = "#bfcbda"
    success: str = "#1b6e4a"
    warning: str = "#6f4c00"
    warning_soft: str = "#f9e8c4"
    error: str = "#a8232f"
    info: str = "#0f6672"
    ribbon: str = "#a83f06"
    ribbon_soft: str = "#fbe3d3"


@dataclass
class SepiaTheme(Theme):
    """Parchment: warm paper and a blue ribbon."""
    name: str = "sepia"
    label: str = "Parchment"
    background_primary: str = "#f4ead5"
    background_secondary: str = "#fbf5e6"
    background_tertiary: str = "#e6d8bc"
    text_primary: str = "#35281a"
    text_secondary: str = "#67553d"
    text_disabled: str = "#9c8a6e"
    accent_primary: str = "#6b3a1e"
    accent_secondary: str = "#552d16"
    accent_tertiary: str = "#40210f"
    text_on_accent: str = "#fff9ec"
    accent_soft: str = "#e9d3ae"
    hover: str = "#ecdfc4"
    border_color: str = "#cdbb98"
    success: str = "#3f6212"
    warning: str = "#6b4300"
    warning_soft: str = "#f2d9a0"
    error: str = "#9b2420"
    info: str = "#1f5673"
    ribbon: str = "#1f5673"
    ribbon_soft: str = "#d5e3e6"


@dataclass
class DarkTheme(Theme):
    """Night: dark green for the evening."""
    name: str = "dark"
    label: str = "Night"
    dark: bool = True
    background_primary: str = "#172427"
    background_secondary: str = "#1e2d30"
    background_tertiary: str = "#0f1a1c"
    text_primary: str = "#e4ecea"
    text_secondary: str = "#a6b6b6"
    text_disabled: str = "#6d8081"
    accent_primary: str = "#7cc9b5"
    accent_secondary: str = "#94d8c6"
    accent_tertiary: str = "#63b3a0"
    text_on_accent: str = "#0b2621"
    accent_soft: str = "#1f423c"
    hover: str = "#24363a"
    border_color: str = "#3a4d51"
    success: str = "#7fd1a0"
    warning: str = "#f0c878"
    warning_soft: str = "#43361a"
    error: str = "#f59a9a"
    info: str = "#8ac6e0"
    ribbon: str = "#f07a98"
    ribbon_soft: str = "#4a2431"


@dataclass
class HighContrastTheme(Theme):
    """High contrast: black, white and yellow."""
    name: str = "high_contrast"
    label: str = "High contrast"
    dark: bool = True
    background_primary: str = "#000000"
    background_secondary: str = "#000000"
    background_tertiary: str = "#1a1a1a"
    text_primary: str = "#ffffff"
    text_secondary: str = "#e6e6e6"
    text_disabled: str = "#9a9a9a"
    accent_primary: str = "#ffe600"
    accent_secondary: str = "#fff27a"
    accent_tertiary: str = "#d6c200"
    text_on_accent: str = "#000000"
    accent_soft: str = "#333000"
    hover: str = "#262626"
    border_color: str = "#8f8f8f"
    success: str = "#5dff8f"
    warning: str = "#ffe600"
    warning_soft: str = "#332e00"
    error: str = "#ff9c9c"
    info: str = "#7fe3ff"
    ribbon: str = "#ff8a3d"
    ribbon_soft: str = "#3d1c00"


_shown: Theme = LightTheme()


def now() -> Theme:
    """The theme in use, for what a widget paints itself. Everything else gets its colours from the style sheet."""
    return _shown


def use(theme: Theme) -> None:
    global _shown
    _shown = theme


THEMES = (LightTheme, HarbourTheme, SepiaTheme, DarkTheme, HighContrastTheme)            # in the order they are offered
LABELS = {t.name: t.label for t in THEMES}
