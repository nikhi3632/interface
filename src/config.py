"""Configuration for P&ID Query System."""

import tomllib
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class ModelConfig:
    """VLM model configuration."""

    name: str = "claude-sonnet-4-20250514"
    max_tokens_extract: int = 6000
    max_tokens_verify: int = 2000


@dataclass
class PathsConfig:
    """File paths configuration."""

    extractions_dir: str = "extractions"
    ground_truth_dir: str = "ground_truth"


@dataclass
class MatchingConfig:
    """Fuzzy matching thresholds."""

    tag_threshold: int = 85
    value_threshold: int = 80


@dataclass
class MetricsConfig:
    """Evaluation metrics configuration."""

    # Weights for weighted score (must sum to 1.0)
    weight_equipment: float = 0.25
    weight_attributes: float = 0.25
    weight_connections: float = 0.50

    # Quality thresholds
    threshold_excellent: float = 0.90
    threshold_good: float = 0.80
    threshold_acceptable: float = 0.65


@dataclass
class ISAConfig:
    """ISA-5.1 P&ID tag convention patterns."""

    # Variable letters (first letter of instrument tag)
    variables: dict[str, str] = field(
        default_factory=lambda: {
            "L": "level",
            "P": "pressure",
            "T": "temperature",
            "F": "flow",
            "A": "analysis",
            "D": "density",
            "H": "hand",
            "S": "speed",
            "W": "weight",
        }
    )

    # Function letters (subsequent letters)
    functions: dict[str, str] = field(
        default_factory=lambda: {
            "I": "indicator",
            "C": "controller",
            "T": "transmitter",
            "V": "valve",
            "S": "switch",
            "A": "alarm",
            "H": "high",
            "L": "low",
            "G": "gauge",
            "R": "recorder",
            "E": "element",
        }
    )

    # Equipment type prefixes
    equipment_prefixes: dict[str, str] = field(
        default_factory=lambda: {
            "V": "vessel",
            "P": "pump",
            "E": "exchanger",
            "C": "compressor",
            "T": "tank",
            "R": "reactor",
            "D": "drum",
            "K": "compressor",
            "F": "filter",
        }
    )


@dataclass
class Config:
    """Root configuration."""

    model: ModelConfig = field(default_factory=ModelConfig)
    paths: PathsConfig = field(default_factory=PathsConfig)
    matching: MatchingConfig = field(default_factory=MatchingConfig)
    metrics: MetricsConfig = field(default_factory=MetricsConfig)
    isa: ISAConfig = field(default_factory=ISAConfig)

    @classmethod
    def load(cls, path: str | Path | None = None) -> Config:
        """Load config from TOML file, falling back to defaults."""
        config = cls()

        if path is None:
            path = Path("pid_config.toml")

        if isinstance(path, str):
            path = Path(path)

        if path.exists():
            with open(path, "rb") as f:
                data = tomllib.load(f)

            # Model config
            if "model" in data:
                for key, value in data["model"].items():
                    if hasattr(config.model, key):
                        setattr(config.model, key, value)

            # Paths config
            if "paths" in data:
                for key, value in data["paths"].items():
                    if hasattr(config.paths, key):
                        setattr(config.paths, key, value)

            # Matching config
            if "matching" in data:
                for key, value in data["matching"].items():
                    if hasattr(config.matching, key):
                        setattr(config.matching, key, value)

            # Metrics config
            if "metrics" in data:
                for key, value in data["metrics"].items():
                    if hasattr(config.metrics, key):
                        setattr(config.metrics, key, value)

            # ISA config
            if "isa" in data:
                if "variables" in data["isa"]:
                    config.isa.variables.update(data["isa"]["variables"])
                if "functions" in data["isa"]:
                    config.isa.functions.update(data["isa"]["functions"])
                if "equipment_prefixes" in data["isa"]:
                    config.isa.equipment_prefixes.update(data["isa"]["equipment_prefixes"])

        return config


# Global config instance (lazy loaded)
_config: Config | None = None


def get_config() -> Config:
    """Get the global config instance."""
    global _config
    if _config is None:
        _config = Config.load()
    return _config


def reload_config(path: str | Path | None = None) -> Config:
    """Reload config from file."""
    global _config
    _config = Config.load(path)
    return _config
