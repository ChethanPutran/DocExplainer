import logging
from pathlib import Path

from doc_explainer.config.backend import BackendConfig
from doc_explainer.config.log_files import file_handler


def rotating_file(path, log_config) -> logging.Handler:
    """The file handler the logging settings ask for (``logging.rotate``, sizes, days)."""
    return file_handler(path, log_config.rotate, log_config.max_file_size_mb, log_config.backup_count, log_config.keep_days)


def setup_logging(config: BackendConfig) -> None:
    """Configure application logging."""

    log_config = config.logging

    level = getattr(
        logging,
        log_config.level.upper(),
        logging.INFO,
    )

    handlers = []

    if log_config.console_enabled:
        console_handler = logging.StreamHandler()
        handlers.append(console_handler)

    if log_config.file_enabled:
        log_dir = log_config.log_directory
        log_dir = Path(log_dir).expanduser()
        log_dir.mkdir(parents=True, exist_ok=True)

        log_file = log_dir / log_config.log_file

        file_handler = rotating_file(log_file, log_config)

        handlers.append(file_handler)

    logging.basicConfig(
        level=level,
        format=(
            "%(asctime)s - "
            "%(name)s - "
            "%(levelname)s - "
            "%(message)s"
        ),
        handlers=handlers,
        force=True,
    )

    # Hide the chatter of libraries that log every request / progress step (configured in backend_config.yaml).
    quiet = getattr(logging, str(log_config.quiet_level).upper(), logging.WARNING)
    for name in log_config.quiet:
        logging.getLogger(name).setLevel(quiet)