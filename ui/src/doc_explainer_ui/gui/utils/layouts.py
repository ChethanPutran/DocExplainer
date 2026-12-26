"""Emptying a layout safely."""
from PySide6.QtWidgets import QLayout


def clear_layout(layout: QLayout) -> None:
    """Remove and delete every widget in ``layout``.

    The widgets leave their parent at once, not only when they are deleted: a button whose handler holds the panel can be
    the last thing that keeps the panel alive. Deleting the button then deletes the panel, and with it, if they were still its
    children, the same widgets a second time (a crash).
    """
    while layout.count():
        widget = layout.takeAt(0).widget()
        if widget is not None:
            widget.setParent(None)
            widget.deleteLater()
