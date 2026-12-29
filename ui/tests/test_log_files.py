"""The app's log files are its own, rotated as the settings say (ISS-0086)."""
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

import pytest
import yaml

from doc_explainer_ui.config import UIConfig
from doc_explainer_ui.gui.utils import log_files
from doc_explainer_ui.gui.utils.log_files import DailyFileHandler

ROOT = Path(__file__).resolve().parents[2]


def test_the_app_and_the_service_have_the_same_module_word_for_word():
    service = ROOT / "src" / "doc_explainer" / "config" / "log_files.py"
    if not service.exists():
        pytest.skip("the service's source is not next to the app")
    assert Path(log_files.__file__).read_text() == service.read_text()


def test_the_app_never_writes_into_the_files_of_the_service():
    service = yaml.safe_load((ROOT / "src" / "doc_explainer" / "config" / "defaults" / "backend_config.yaml").read_text())["logging"]
    mine = UIConfig().logging
    assert {mine.log_file, mine.http_log_file} == {"ui.log", "ui_http.log"}
    assert not {mine.log_file, mine.http_log_file} & {service["log_file"], service["http_log_file"]}


def test_the_settings_choose_the_rotation(tmp_path):
    config = UIConfig()
    h = config.logging.handler(tmp_path / "ui.log")
    assert isinstance(h, RotatingFileHandler) and h.backupCount == 5 and h.maxBytes == 10 * 1024 * 1024
    h.close()
    config.logging.rotate = "daily"
    h = config.logging.handler(tmp_path / "ui.log")
    assert isinstance(h, DailyFileHandler) and h.keep_days == 14
    h.close()


def test_the_app_log_rotates(tmp_path):
    from doc_explainer_ui.main import configure_logging
    config = UIConfig()
    config.logging.max_file_size_mb, config.logging.backup_count = 300 / 1024 / 1024, 2
    root = logging.getLogger()
    before = root.handlers[:]
    try:
        configure_logging(tmp_path / "ui.log", "INFO", config.logging.handler(tmp_path / "ui.log"))
        for i in range(40):
            logging.getLogger("doc_explainer.test").info("message %d %s", i, "z" * 30)
        for h in root.handlers:
            h.flush()
        assert (tmp_path / "ui.log.1").exists() and (tmp_path / "ui.log.2").exists()
    finally:
        for h in root.handlers[:]:
            root.removeHandler(h)
            h.close()
        for h in before:
            root.addHandler(h)
