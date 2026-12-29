"""Backend service settings. Every default lives in ``defaults/backend_config.yaml`` (see ``layered``)."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

import yaml

from .layered import CONFIG_DIR, difference, known_keys_only, load_layered, packaged_defaults

_D = packaged_defaults("backend_config")
_LOG_LEVELS = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}


@dataclass
class KnowledgeGraphConfig:
    enabled: bool = _D["knowledge_graph"]["enabled"]


@dataclass
class EmbeddingConfig:
    model: str = _D["embeddings"]["model"]
    engine: str = _D["embeddings"]["engine"]
    check_for_updates: bool = _D["embeddings"]["check_for_updates"]
    where: str = _D["embeddings"]["where"]
    online_provider: Optional[str] = _D["embeddings"]["online_provider"]
    online_model: Optional[str] = _D["embeddings"]["online_model"]


@dataclass
class OcrConfig:
    where: str = _D["ocr"]["where"]


@dataclass
class LearnerConfig:
    carry_over: bool = _D["learner"]["carry_over"]


@dataclass
class ReviewConfig:
    daily_limit: int = _D["review"]["daily_limit"]


@dataclass
class LoggingConfig:
    level: str = _D["logging"]["level"]
    log_directory: str = _D["logging"]["log_directory"]
    log_file: str = _D["logging"]["log_file"]
    http_log_file: str = _D["logging"]["http_log_file"]
    quiet_level: str = _D["logging"]["quiet_level"]
    quiet: list = field(default_factory=lambda: list(_D["logging"]["quiet"]))
    console_enabled: bool = _D["logging"]["console_enabled"]
    file_enabled: bool = _D["logging"]["file_enabled"]
    max_file_size_mb: int = _D["logging"]["max_file_size_mb"]
    backup_count: int = _D["logging"]["backup_count"]
    rotate: str = _D["logging"]["rotate"]
    keep_days: int = _D["logging"]["keep_days"]


@dataclass
class ModelwrightConfig:
    url: str = _D["modelwright"]["url"]
    project: str = _D["modelwright"]["project"]
    studio_url: str = _D["modelwright"]["studio_url"]
    token_env: str = _D["modelwright"]["token_env"]
    timeout_seconds: float = _D["modelwright"]["timeout_seconds"]
    allow_remote: bool = _D["modelwright"]["allow_remote"]


@dataclass
class LabConfig:
    max_paper_chars: int = _D["lab"]["max_paper_chars"]
    repair_rounds: int = _D["lab"]["repair_rounds"]


@dataclass
class SynthesisConfig:
    max_paper_chars: int = _D["synthesis"]["max_paper_chars"]


@dataclass
class ResearchConfig:
    max_paper_chars: int = _D["research"]["max_paper_chars"]
    max_reference_chars: int = _D["research"]["max_reference_chars"]
    areas: list = field(default_factory=lambda: [dict(a) for a in _D["research"]["areas"]])


@dataclass
class BackendConfig:
    knowledge_graph: KnowledgeGraphConfig = field(default_factory=KnowledgeGraphConfig)
    embeddings: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    learner: LearnerConfig = field(default_factory=LearnerConfig)
    review: ReviewConfig = field(default_factory=ReviewConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    modelwright: ModelwrightConfig = field(default_factory=ModelwrightConfig)
    lab: LabConfig = field(default_factory=LabConfig)
    synthesis: SynthesisConfig = field(default_factory=SynthesisConfig)
    research: ResearchConfig = field(default_factory=ResearchConfig)
    ocr: OcrConfig = field(default_factory=OcrConfig)

    @classmethod
    def load(cls, filepath: Optional[str] = None) -> "BackendConfig":
        """defaults <- user file (``filepath`` or ``~/.doc_explainer/config/backend_config.yaml``) <- environment."""
        data = load_layered("backend_config", filepath)
        cfg = cls(
            knowledge_graph=KnowledgeGraphConfig(**known_keys_only(KnowledgeGraphConfig, data.get("knowledge_graph"))),
            embeddings=EmbeddingConfig(**known_keys_only(EmbeddingConfig, data.get("embeddings"))),
            learner=LearnerConfig(**known_keys_only(LearnerConfig, data.get("learner"))),
            review=ReviewConfig(**known_keys_only(ReviewConfig, data.get("review"))),
            logging=LoggingConfig(**known_keys_only(LoggingConfig, data.get("logging"))),
            modelwright=ModelwrightConfig(**known_keys_only(ModelwrightConfig, data.get("modelwright"))),
            lab=LabConfig(**known_keys_only(LabConfig, data.get("lab"))),
            synthesis=SynthesisConfig(**known_keys_only(SynthesisConfig, data.get("synthesis"))),
            research=ResearchConfig(**known_keys_only(ResearchConfig, data.get("research"))),
            ocr=OcrConfig(**known_keys_only(OcrConfig, data.get("ocr"))),
        )
        cfg.logging.level = str(cfg.logging.level).upper()
        return cfg

    def validate(self) -> None:
        if self.logging.level not in _LOG_LEVELS:
            raise ValueError(f"Invalid logging level: {self.logging.level}. Expected one of {sorted(_LOG_LEVELS)}.")
        if self.logging.max_file_size_mb <= 0:
            raise ValueError("logging.max_file_size_mb must be greater than 0.")
        if self.logging.backup_count < 0:
            raise ValueError("logging.backup_count cannot be negative.")
        if self.review.daily_limit < 1:
            raise ValueError("review.daily_limit must be at least 1.")
        if self.ocr.where not in ("local", "online"):
            raise ValueError(f"ocr.where is {self.ocr.where!r}; use local or online.")
        if not self.embeddings.model:
            raise ValueError("embeddings.model cannot be empty.")
        if not str(self.modelwright.url).startswith(("http://", "https://")):
            raise ValueError("modelwright.url must start with http:// or https://.")
        if "{graph_id}" not in self.modelwright.studio_url:
            raise ValueError("modelwright.studio_url must contain {graph_id}.")
        if self.modelwright.timeout_seconds <= 0:
            raise ValueError("modelwright.timeout_seconds must be greater than 0.")
        if self.lab.max_paper_chars < 1000:
            raise ValueError("lab.max_paper_chars must be at least 1000.")
        if self.synthesis.max_paper_chars < 1000:
            raise ValueError("synthesis.max_paper_chars must be at least 1000.")
        if self.research.max_paper_chars < 1000 or self.research.max_reference_chars < 1000:
            raise ValueError("research.max_paper_chars and research.max_reference_chars must be at least 1000.")
        ids = [a.get("id") for a in self.research.areas if isinstance(a, dict) and a.get("name")]
        if not ids or len(ids) != len(self.research.areas) or not all(ids) or len(set(ids)) < len(ids):
            raise ValueError("research.areas needs at least one area, each with a name and an id of its own.")
        if not 0 <= self.lab.repair_rounds <= 10:
            raise ValueError("lab.repair_rounds must be between 0 and 10.")

    @property
    def log_directory(self) -> Path:
        return Path(self.logging.log_directory).expanduser()

    @property
    def log_file(self) -> Path:
        return self.log_directory / self.logging.log_file

    @property
    def http_log_file(self) -> Path:
        return self.log_directory / self.logging.http_log_file

    def to_dict(self) -> dict:
        return asdict(self)

    def save(self, filepath: Optional[str] = None) -> None:
        """Write only what differs from the defaults."""
        path = Path(filepath).expanduser() if filepath else CONFIG_DIR / "backend_config.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(difference(self.to_dict(), packaged_defaults("backend_config")), sort_keys=False), encoding="utf-8")
