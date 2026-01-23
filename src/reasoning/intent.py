"""Intent parsing for P&ID queries.

Domain-agnostic implementation:
- All domain knowledge loaded from intents.yaml
- Python code is generic and reusable
- Deterministic TF-IDF classification
"""

import math
import re
from collections import Counter
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

import yaml


class Intent(Enum):
    """Query intent types."""

    ATTRIBUTE_LOOKUP = "ATTRIBUTE_LOOKUP"
    UPSTREAM_TRACE = "UPSTREAM_TRACE"
    DOWNSTREAM_TRACE = "DOWNSTREAM_TRACE"
    INSTRUMENTS = "INSTRUMENTS"
    EQUIPMENT_INFO = "EQUIPMENT_INFO"
    PATH_FIND = "PATH_FIND"
    CONTROL_LOOPS = "CONTROL_LOOPS"
    RELATED_EQUIPMENT = "RELATED_EQUIPMENT"
    LINE_INFO = "LINE_INFO"
    LINES_FOR_EQUIPMENT = "LINES_FOR_EQUIPMENT"
    LINES_BY_SERVICE = "LINES_BY_SERVICE"
    OVERPRESSURE_PROTECTION = "OVERPRESSURE_PROTECTION"
    RELIEF_PATH = "RELIEF_PATH"
    FAILURE_IMPACT = "FAILURE_IMPACT"
    COMPLIANCE_RELIEF = "COMPLIANCE_RELIEF"
    COMPLIANCE_REDUNDANCY = "COMPLIANCE_REDUNDANCY"
    UNPROTECTED_EQUIPMENT = "UNPROTECTED_EQUIPMENT"
    UNKNOWN = "UNKNOWN"


@dataclass
class ParsedQuery:
    """Result of parsing a query."""

    intent: Intent
    entity_raw: str
    attribute: str | None = None
    entity_raw_2: str | None = None
    confidence: float = 0.0


class TFIDFClassifier:
    """Generic TF-IDF classifier. No domain knowledge - learns from examples."""

    def __init__(self):
        self.idf: dict[str, float] = {}
        self.example_vectors: list[tuple[dict[str, float], str]] = []

    def fit(self, intent_examples: dict[str, list[str]]) -> None:
        """Build TF-IDF model from examples."""
        examples: list[tuple[str, str]] = []
        for intent_name, example_list in intent_examples.items():
            for example in example_list:
                normalized = self._normalize(example)
                examples.append((normalized, intent_name))

        # Compute IDF
        doc_count = len(examples)
        word_doc_counts: Counter[str] = Counter()
        for text, _ in examples:
            for word in set(self._tokenize(text)):
                word_doc_counts[word] += 1

        self.idf = {
            word: math.log(doc_count / count)
            for word, count in word_doc_counts.items()
        }

        # Pre-compute vectors
        self.example_vectors = [
            (self._compute_tfidf(text), intent_name)
            for text, intent_name in examples
        ]

    def predict(self, query: str) -> tuple[str, float]:
        """Predict intent. Returns (intent_name, confidence)."""
        query_vector = self._compute_tfidf(self._normalize(query))
        if not query_vector:
            return "UNKNOWN", 0.0

        best_intent = "UNKNOWN"
        best_score = 0.0

        for example_vector, intent_name in self.example_vectors:
            score = self._cosine_similarity(query_vector, example_vector)
            if score > best_score:
                best_score = score
                best_intent = intent_name

        return best_intent, best_score

    def _normalize(self, text: str) -> str:
        """Remove placeholders and lowercase."""
        return re.sub(r'\{[^}]+\}', '', text).lower().strip()

    def _tokenize(self, text: str) -> list[str]:
        """Split into words."""
        return re.findall(r'[a-z0-9]+', text.lower())

    def _compute_tfidf(self, text: str) -> dict[str, float]:
        """Compute TF-IDF vector."""
        words = self._tokenize(text)
        if not words:
            return {}

        tf = Counter(words)
        total = len(words)

        return {
            word: (count / total) * self.idf.get(word, 0.0)
            for word, count in tf.items()
            if self.idf.get(word, 0.0) > 0
        }

    def _cosine_similarity(self, v1: dict[str, float], v2: dict[str, float]) -> float:
        """Cosine similarity between sparse vectors."""
        if not v1 or not v2:
            return 0.0

        keys = set(v1) | set(v2)
        dot = sum(v1.get(k, 0) * v2.get(k, 0) for k in keys)
        mag1 = math.sqrt(sum(v ** 2 for v in v1.values()))
        mag2 = math.sqrt(sum(v ** 2 for v in v2.values()))

        if mag1 == 0 or mag2 == 0:
            return 0.0
        return dot / (mag1 * mag2)


class IntentParser:
    """Parse queries into intents. Loads domain knowledge from config file."""

    MIN_CONFIDENCE = 0.15
    CONFIG_FILE = "intents.yaml"

    def __init__(
        self,
        known_tags: set[str] | None = None,
        known_lines: set[str] | None = None,
        config_path: str | Path | None = None,
    ):
        self.known_tags = {t.lower() for t in (known_tags or set())}
        self.known_lines = {ln.lower() for ln in (known_lines or set())}
        self._tag_pattern = re.compile(r'\b([a-z]{1,4}-?\d+[a-z]?)\b', re.IGNORECASE)

        # Load config
        if config_path is None:
            config_path = Path(__file__).parent / self.CONFIG_FILE
        self.config = self._load_config(config_path)

        # Build classifier
        self.classifier = TFIDFClassifier()
        # Extract examples from nested YAML structure
        intent_examples = {}
        for intent_name, intent_data in self.config.get("intents", {}).items():
            if isinstance(intent_data, dict) and "examples" in intent_data:
                intent_examples[intent_name] = intent_data["examples"]
            elif isinstance(intent_data, list):
                intent_examples[intent_name] = intent_data
        self.classifier.fit(intent_examples)

    def _load_config(self, path: str | Path) -> dict[str, Any]:
        """Load configuration from YAML file."""
        path = Path(path)
        if not path.exists():
            return {"intents": {}, "attributes": {}, "service_codes": {}}

        with open(path) as f:
            return yaml.safe_load(f) or {}

    def parse(self, query: str) -> ParsedQuery:
        """Parse query into intent and entities."""
        query_lower = query.lower().strip().rstrip("?")

        # Special case: path queries
        if self._is_path_query(query_lower):
            return self._parse_path_query(query_lower)

        # Classify
        intent_name, confidence = self.classifier.predict(query_lower)

        # Convert to enum
        try:
            intent = Intent[intent_name]
        except KeyError:
            intent = Intent.UNKNOWN

        # Check minimum confidence
        if confidence < self.MIN_CONFIDENCE:
            entity = self._extract_entity(query_lower)
            if entity:
                return ParsedQuery(Intent.EQUIPMENT_INFO, entity, confidence=confidence)
            return ParsedQuery(Intent.UNKNOWN, "", confidence=confidence)

        # Extract entity
        entity = self._extract_entity(query_lower)

        # Extract attribute
        attribute = None
        if intent == Intent.ATTRIBUTE_LOOKUP:
            attribute = self._extract_attribute(query_lower)

        # Extract service code
        if intent == Intent.LINES_BY_SERVICE:
            entity = self._extract_service_code(query_lower) or entity

        return ParsedQuery(intent, entity, attribute, confidence=confidence)

    def _is_path_query(self, query: str) -> bool:
        """Check for path-finding query."""
        path_words = {"path", "trace", "between", "route", "connected to"}
        has_path = any(w in query for w in path_words)
        has_two_tags = len(self._tag_pattern.findall(query)) >= 2
        return has_path and has_two_tags

    def _parse_path_query(self, query: str) -> ParsedQuery:
        """Parse path query."""
        tags = self._tag_pattern.findall(query)
        if len(tags) >= 2:
            return ParsedQuery(
                Intent.PATH_FIND,
                tags[0].upper(),
                entity_raw_2=tags[1].upper(),
                confidence=1.0,
            )
        return ParsedQuery(Intent.PATH_FIND, "", confidence=0.0)

    def _extract_entity(self, query: str) -> str:
        """Extract equipment tag."""
        # Known tags - prefer longest
        best = ""
        for tag in self.known_tags:
            if tag in query and len(tag) > len(best):
                best = tag
        if best:
            return best.upper()

        # Known lines
        for line in self.known_lines:
            if line in query:
                return line

        # Tag pattern
        matches = self._tag_pattern.findall(query)
        if matches:
            return max(matches, key=len).upper()

        return ""

    def _extract_attribute(self, query: str) -> str | None:
        """Extract attribute from config patterns."""
        attributes = self.config.get("attributes", {})
        for attr_name, patterns in attributes.items():
            for pattern in patterns:
                if pattern.lower() in query:
                    return attr_name
        return None

    def _extract_service_code(self, query: str) -> str:
        """Extract service code from config."""
        service_codes = self.config.get("service_codes", {})
        for code, patterns in service_codes.items():
            for pattern in patterns:
                if pattern.lower() in query:
                    return code
        return ""
