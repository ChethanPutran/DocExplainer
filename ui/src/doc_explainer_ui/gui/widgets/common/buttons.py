"""Which button of a window stands out."""
from PySide6.QtWidgets import QPushButton


def plain(*buttons: QPushButton) -> None:
    """These do not stand out. One filled button for each step says what most readers want next."""
    for button in buttons:
        button.setProperty("flat", True)
