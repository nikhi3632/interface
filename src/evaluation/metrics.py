"""
Extraction Quality Metrics

Defines metrics for evaluating P&ID extraction quality against ground truth.

## Metrics Definitions

### Equipment Metrics
- **Precision**: Extracted equipment that exists in ground truth / Total extracted
- **Recall**: Ground truth equipment that was extracted / Total in ground truth
- **Tag Accuracy**: Tags that match exactly (case-insensitive)
- **Type Accuracy**: Equipment with correct type classification

### Attribute Metrics
- **Precision**: Extracted attributes that are correct / Total extracted attributes
- **Recall**: Ground truth attributes captured / Total ground truth attributes
- **Value Accuracy**: Attribute values that match (fuzzy matching for units/formatting)

### Connection Metrics
- **Precision**: Extracted connections that exist / Total extracted connections
- **Recall**: Ground truth connections captured / Total ground truth connections
- **Type Accuracy**: Connections with correct type (process/instrument/etc)
- **Relation Accuracy**: Connections with correct relation (inlet/outlet/etc)

### Overall Score
- **F1 Score**: Harmonic mean of precision and recall for each category
- **Weighted Score**: Combined score with weights (equipment: 0.3, attributes: 0.3, connections: 0.4)
"""

import re
from dataclasses import dataclass, field

from rapidfuzz import fuzz

from src.config import get_config


@dataclass
class MetricResult:
    """Result for a single metric."""

    precision: float = 0.0
    recall: float = 0.0
    f1: float = 0.0

    true_positives: int = 0
    false_positives: int = 0
    false_negatives: int = 0

    def calculate_f1(self):
        """Calculate F1 from precision and recall."""
        if self.precision + self.recall > 0:
            self.f1 = 2 * (self.precision * self.recall) / (self.precision + self.recall)
        else:
            self.f1 = 0.0


@dataclass
class ExtractionMetrics:
    """Complete extraction metrics."""

    equipment: MetricResult = field(default_factory=MetricResult)
    attributes: MetricResult = field(default_factory=MetricResult)
    connections: MetricResult = field(default_factory=MetricResult)

    type_accuracy: float = 0.0
    relation_accuracy: float = 0.0

    overall_f1: float = 0.0
    weighted_score: float = 0.0

    def calculate_overall(self):
        """Calculate overall scores."""
        config = get_config()

        # Simple average F1
        self.overall_f1 = (self.equipment.f1 + self.attributes.f1 + self.connections.f1) / 3

        # Weighted score (connections matter most for P&ID)
        self.weighted_score = (
            config.metrics.weight_equipment * self.equipment.f1
            + config.metrics.weight_attributes * self.attributes.f1
            + config.metrics.weight_connections * self.connections.f1
        )

    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return {
            "equipment": {
                "precision": round(self.equipment.precision, 3),
                "recall": round(self.equipment.recall, 3),
                "f1": round(self.equipment.f1, 3),
                "true_positives": self.equipment.true_positives,
                "false_positives": self.equipment.false_positives,
                "false_negatives": self.equipment.false_negatives,
            },
            "attributes": {
                "precision": round(self.attributes.precision, 3),
                "recall": round(self.attributes.recall, 3),
                "f1": round(self.attributes.f1, 3),
                "true_positives": self.attributes.true_positives,
                "false_positives": self.attributes.false_positives,
                "false_negatives": self.attributes.false_negatives,
            },
            "connections": {
                "precision": round(self.connections.precision, 3),
                "recall": round(self.connections.recall, 3),
                "f1": round(self.connections.f1, 3),
                "true_positives": self.connections.true_positives,
                "false_positives": self.connections.false_positives,
                "false_negatives": self.connections.false_negatives,
            },
            "type_accuracy": round(self.type_accuracy, 3),
            "relation_accuracy": round(self.relation_accuracy, 3),
            "overall_f1": round(self.overall_f1, 3),
            "weighted_score": round(self.weighted_score, 3),
        }

    def print_report(self):
        """Print formatted metrics report."""
        print("\n" + "=" * 60)
        print("EXTRACTION QUALITY REPORT")
        print("=" * 60)

        print("\n## Equipment Extraction")
        print(
            f"   Precision: {self.equipment.precision:.1%} ({self.equipment.true_positives} correct / {self.equipment.true_positives + self.equipment.false_positives} extracted)"
        )
        print(
            f"   Recall:    {self.equipment.recall:.1%} ({self.equipment.true_positives} found / {self.equipment.true_positives + self.equipment.false_negatives} actual)"
        )
        print(f"   F1 Score:  {self.equipment.f1:.1%}")

        print("\n## Attribute Extraction")
        print(f"   Precision: {self.attributes.precision:.1%}")
        print(f"   Recall:    {self.attributes.recall:.1%}")
        print(f"   F1 Score:  {self.attributes.f1:.1%}")

        print("\n## Connection Extraction")
        print(f"   Precision: {self.connections.precision:.1%}")
        print(f"   Recall:    {self.connections.recall:.1%}")
        print(f"   F1 Score:  {self.connections.f1:.1%}")
        print(f"   Type Acc:  {self.type_accuracy:.1%}")
        print(f"   Rel. Acc:  {self.relation_accuracy:.1%}")

        print("\n## Overall")
        print(f"   Average F1:      {self.overall_f1:.1%}")
        print(f"   Weighted Score:  {self.weighted_score:.1%}")
        print("=" * 60)


def normalize_string(s: str) -> str:
    """Normalize string for comparison - handles separators and case."""
    s = s.upper().strip()
    # Normalize all separators to hyphen
    s = re.sub(r"[\s_]+", "-", s)
    # Remove duplicate hyphens
    s = re.sub(r"-+", "-", s)
    return s.strip("-")


def normalize_tag(tag: str) -> str:
    """Normalize equipment tag for comparison."""
    return normalize_string(tag)


def normalize_value(value: str) -> str:
    """Normalize attribute value for comparison."""
    value = " ".join(value.split())
    value = value.replace('"', '"').replace('"', '"')
    return value.strip()


def fuzzy_match_value(v1: str, v2: str, threshold: int | None = None) -> bool:
    """Check if two attribute values are fuzzy matches."""
    if threshold is None:
        threshold = get_config().matching.value_threshold

    v1_norm = normalize_value(v1).lower()
    v2_norm = normalize_value(v2).lower()

    # Exact match
    if v1_norm == v2_norm:
        return True

    # One contains the other (for partial matches like "225 PSIG" vs "225 PSIG @ 300°F")
    if v1_norm in v2_norm or v2_norm in v1_norm:
        return True

    # Extract numbers and compare
    nums1 = set(re.findall(r"\d+\.?\d*", v1_norm))
    nums2 = set(re.findall(r"\d+\.?\d*", v2_norm))
    if nums1 and nums1 == nums2:
        return True

    # Fuzzy match
    return fuzz.ratio(v1_norm, v2_norm) >= threshold


def connection_key(conn: dict, bidirectional: bool = False) -> tuple:
    """Create comparable key for a connection.

    Args:
        conn: Connection dict
        bidirectional: If True, return sorted tuple so A→B == B→A
    """
    from_tag = normalize_string(conn.get("from", ""))
    to_tag = normalize_string(conn.get("to", ""))

    if bidirectional:
        return tuple(sorted([from_tag, to_tag]))
    return (from_tag, to_tag)


def evaluate_extraction(
    extraction: dict,
    ground_truth: dict,
) -> ExtractionMetrics:
    """
    Evaluate extraction against ground truth.

    Args:
        extraction: Extracted data from P&ID
        ground_truth: Manual ground truth annotations

    Returns:
        ExtractionMetrics with all scores
    """
    metrics = ExtractionMetrics()

    # === Equipment Evaluation ===
    extracted_tags = {normalize_tag(e["tag"]) for e in extraction.get("equipment", [])}
    gt_tags = {normalize_tag(e["tag"]) for e in ground_truth.get("equipment", [])}

    equipment_tp = extracted_tags & gt_tags
    equipment_fp = extracted_tags - gt_tags
    equipment_fn = gt_tags - extracted_tags

    metrics.equipment.true_positives = len(equipment_tp)
    metrics.equipment.false_positives = len(equipment_fp)
    metrics.equipment.false_negatives = len(equipment_fn)

    if extracted_tags:
        metrics.equipment.precision = len(equipment_tp) / len(extracted_tags)
    if gt_tags:
        metrics.equipment.recall = len(equipment_tp) / len(gt_tags)
    metrics.equipment.calculate_f1()

    # === Attribute Evaluation ===
    # Build attribute dictionaries
    extracted_attrs = {}
    for equip in extraction.get("equipment", []):
        tag = normalize_tag(equip["tag"])
        for attr_name, attr_value in equip.get("attributes", {}).items():
            extracted_attrs[(tag, attr_name.lower())] = normalize_value(str(attr_value))

    gt_attrs = {}
    for equip in ground_truth.get("equipment", []):
        tag = normalize_tag(equip["tag"])
        for attr_name, attr_value in equip.get("attributes", {}).items():
            gt_attrs[(tag, attr_name.lower())] = normalize_value(str(attr_value))

    # Compare attributes
    attr_tp = 0
    attr_fp = 0
    attr_fn = 0

    for key, value in extracted_attrs.items():
        if key in gt_attrs:
            # Check if value matches using fuzzy matching
            gt_value = gt_attrs[key]
            if fuzzy_match_value(value, gt_value):
                attr_tp += 1
            else:
                attr_fp += 1  # Wrong value
        else:
            attr_fp += 1  # Extra attribute

    for key in gt_attrs:
        if key not in extracted_attrs:
            attr_fn += 1  # Missing attribute

    metrics.attributes.true_positives = attr_tp
    metrics.attributes.false_positives = attr_fp
    metrics.attributes.false_negatives = attr_fn

    if extracted_attrs:
        metrics.attributes.precision = attr_tp / len(extracted_attrs)
    if gt_attrs:
        metrics.attributes.recall = attr_tp / len(gt_attrs)
    metrics.attributes.calculate_f1()

    # === Connection Evaluation ===
    # Use bidirectional matching (A→B matches B→A for instrument connections)
    extracted_conns_directed = {connection_key(c, bidirectional=False): c for c in extraction.get("connections", [])}
    gt_conns_directed = {connection_key(c, bidirectional=False): c for c in ground_truth.get("connections", [])}

    # Also create bidirectional keys for matching
    extracted_conns_bidir = {connection_key(c, bidirectional=True): c for c in extraction.get("connections", [])}
    gt_conns_bidir = {connection_key(c, bidirectional=True): c for c in ground_truth.get("connections", [])}

    # Try directed match first, then bidirectional
    conn_tp_keys = set()
    matched_gt_keys = set()

    for ext_key in extracted_conns_directed.keys():
        if ext_key in gt_conns_directed:
            conn_tp_keys.add(ext_key)
            matched_gt_keys.add(ext_key)

    # Try bidirectional match for remaining
    for ext_bidir_key, ext_conn in extracted_conns_bidir.items():
        ext_directed_key = connection_key(ext_conn, bidirectional=False)
        if ext_directed_key in conn_tp_keys:
            continue  # Already matched

        if ext_bidir_key in gt_conns_bidir:
            # Found bidirectional match
            gt_conn = gt_conns_bidir[ext_bidir_key]
            gt_directed_key = connection_key(gt_conn, bidirectional=False)
            if gt_directed_key not in matched_gt_keys:
                conn_tp_keys.add(ext_directed_key)
                matched_gt_keys.add(gt_directed_key)

    # Use original directed keys for reporting
    extracted_conns = extracted_conns_directed
    gt_conns = gt_conns_directed

    conn_fp_keys = set(extracted_conns.keys()) - conn_tp_keys
    conn_fn_keys = set(gt_conns.keys()) - matched_gt_keys

    metrics.connections.true_positives = len(conn_tp_keys)
    metrics.connections.false_positives = len(conn_fp_keys)
    metrics.connections.false_negatives = len(conn_fn_keys)

    if extracted_conns:
        metrics.connections.precision = len(conn_tp_keys) / len(extracted_conns)
    if gt_conns:
        metrics.connections.recall = len(conn_tp_keys) / len(gt_conns)
    metrics.connections.calculate_f1()

    # Type accuracy for matched connections
    type_correct = 0
    relation_correct = 0
    for key in conn_tp_keys:
        ext_conn = extracted_conns[key]
        gt_conn = gt_conns[key]

        if ext_conn.get("type", "").lower() == gt_conn.get("type", "").lower():
            type_correct += 1
        if ext_conn.get("relation", "").lower() == gt_conn.get("relation", "").lower():
            relation_correct += 1

    if conn_tp_keys:
        metrics.type_accuracy = type_correct / len(conn_tp_keys)
        metrics.relation_accuracy = relation_correct / len(conn_tp_keys)

    # Calculate overall scores
    metrics.calculate_overall()

    return metrics
