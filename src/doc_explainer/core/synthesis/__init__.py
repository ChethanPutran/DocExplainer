"""Several papers together: a checked card for each, and tables made from cards (docs/design/d15-compare-papers.md)."""
from .cards import COLUMNS, PROMPT_VERSION
from .export import as_csv, as_markdown
from .models import Cell, Comparison, Entry, Row, SynthesisError
from .service import CardService
from .store import SqliteSynthesisStore

__all__ = ["CardService", "Cell", "Comparison", "COLUMNS", "Entry", "PROMPT_VERSION", "Row", "SqliteSynthesisStore", "SynthesisError", "as_csv", "as_markdown"]
