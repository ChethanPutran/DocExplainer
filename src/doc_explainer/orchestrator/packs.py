"""Parts of the program without Python that are downloaded on request (D26, X8): local OCR is one. The program's entry point
(``scripts/frozen_entry.py``) names the folders such packs go into in ``DOC_EXPLAINER_PACKS``; a pack downloaded while the service runs is
taken up the next time it is needed, without a restart. A source install sets nothing: its packages are installed as usual."""
from __future__ import annotations

import importlib
import logging
import os
import sys
from pathlib import Path

logger = logging.getLogger(__name__)
VARIABLE = "DOC_EXPLAINER_PACKS"


def activate(env=os.environ, path=sys.path) -> bool:
    """Put each pack folder that exists now on the import path. True = one was added (whatever failed to import before may work now)."""
    added = False
    for folder in filter(None, env.get(VARIABLE, "").split(os.pathsep)):
        if Path(folder).is_dir() and folder not in path:
            path.append(folder)
            logger.info("Pack taken up: %s", folder)
            added = True
    if added:
        importlib.invalidate_caches()
    return added
