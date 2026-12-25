"""The models a provider offers, with what they cost: search, sort, pick."""
from __future__ import annotations

from typing import Any, List, Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QPushButton, QTableWidget,
                               QTableWidgetItem, QVBoxLayout, QWidget)

COLUMNS = ("Model", "Input $/1M", "Output $/1M", "Total $/1M", "Pictures", "Context")
SORTS = (("Total cost", 3), ("Input cost", 1), ("Output cost", 2), ("Name", 0))          # name -> column; cheapest first


def total(model: Any) -> Optional[float]:
    """A million tokens in and a million out."""
    return None if model.input_price is None or model.output_price is None else round(model.input_price + model.output_price, 6)


def price(value: Optional[float]) -> str:
    return "" if value is None else "free" if value == 0 else f"${value:.2f}" if value >= 1 else f"${value:.3g}"


class _Number(QTableWidgetItem):
    """Shown as text, sorted as a number; what is not known comes last."""

    def __init__(self, text: str, value: Optional[float]):
        super().__init__(text)
        self.value = float("inf") if value is None else value
        self.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

    def __lt__(self, other) -> bool:
        return self.value < getattr(other, "value", 0)


class ModelTable(QWidget):
    text_model_chosen = Signal(str)
    vision_model_chosen = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search models...")
        self.search.setClearButtonEnabled(True)
        self.only_vision = QCheckBox("Reads pictures")
        self.sort = QComboBox()
        for name, column in SORTS:
            self.sort.addItem(name, column)
        self.sort.setToolTip("Cheapest first. Click a column's title to turn the order round.")
        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().hide()
        self.table.setAlternatingRowColors(True)
        self.table.setMinimumHeight(150)
        self.table.horizontalHeaderItem(3).setToolTip("A million tokens in and a million out")
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.use_text, self.use_vision = QPushButton("Use as model"), QPushButton("Use for pictures")
        top, bottom = QHBoxLayout(), QHBoxLayout()
        top.addWidget(self.search, 1)
        top.addWidget(self.only_vision)
        top.addWidget(QLabel("Sort by"))
        top.addWidget(self.sort)
        bottom.addStretch()
        bottom.addWidget(self.use_text)
        bottom.addWidget(self.use_vision)
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.addLayout(top)
        root.addWidget(self.table)
        root.addLayout(bottom)
        self.search.textChanged.connect(self._filter)
        self.only_vision.toggled.connect(self._filter)
        self.sort.currentIndexChanged.connect(self._sort)
        header.sortIndicatorChanged.connect(self._show_sort)
        self.table.itemSelectionChanged.connect(self._update_buttons)
        self.table.itemDoubleClicked.connect(lambda _: self.use_text.click())
        self.use_text.clicked.connect(lambda: self.text_model_chosen.emit(self.selected()))
        self.use_vision.clicked.connect(lambda: self.vision_model_chosen.emit(self.selected()))
        self._update_buttons()

    def set_models(self, models: List[Any]) -> None:
        self.table.setSortingEnabled(False)                 # or the rows move while they are being filled
        self.table.setRowCount(len(models))
        for r, m in enumerate(models):
            name = QTableWidgetItem(m.id)
            name.setData(Qt.ItemDataRole.UserRole, m.vision)
            name.setToolTip(m.id)
            seeing = {True: "yes", False: "no"}.get(m.vision, "")
            context = f"{m.context // 1000}K" if m.context else ""
            for c, item in enumerate((name, _Number(price(m.input_price), m.input_price), _Number(price(m.output_price), m.output_price),
                                      _Number(price(total(m)), total(m)),
                                      QTableWidgetItem(seeing), _Number(context, m.context or None))):
                self.table.setItem(r, c, item)
        self.table.setSortingEnabled(True)
        self._sort()
        self.only_vision.setEnabled(any(m.vision is not None for m in models))
        if not self.only_vision.isEnabled():
            self.only_vision.setChecked(False)
        self._filter()

    def _sort(self, *_) -> None:
        self.table.sortItems(self.sort.currentData())
        self.table.scrollToTop()

    def _show_sort(self, column: int, _order) -> None:
        """A click on a column's title sorts too: say so in the box."""
        index = self.sort.findData(column)
        if index >= 0:
            self.sort.blockSignals(True)
            self.sort.setCurrentIndex(index)
            self.sort.blockSignals(False)

    def selected(self) -> str:
        row = self.table.currentRow()
        return self.table.item(row, 0).text() if row >= 0 and self.table.selectedItems() else ""

    def shown(self) -> List[str]:
        return [self.table.item(r, 0).text() for r in range(self.table.rowCount()) if not self.table.isRowHidden(r)]

    def _filter(self, *_) -> None:
        words = self.search.text().lower().split()
        for r in range(self.table.rowCount()):
            item = self.table.item(r, 0)
            hide = any(w not in item.text().lower() for w in words) or (
                self.only_vision.isChecked() and item.data(Qt.ItemDataRole.UserRole) is not True)
            self.table.setRowHidden(r, hide)
            if hide and r == self.table.currentRow():
                self.table.clearSelection()
        self._update_buttons()

    def _update_buttons(self) -> None:
        row = self.table.currentRow()
        chosen = bool(self.selected())
        self.use_text.setEnabled(chosen)
        self.use_vision.setEnabled(chosen and self.table.item(row, 0).data(Qt.ItemDataRole.UserRole) is not False)
