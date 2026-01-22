"""Tests for intent parsing."""

import pytest

from src.reasoning.intent import Intent, IntentParser


@pytest.fixture
def parser() -> IntentParser:
    """Create parser with known tags."""
    return IntentParser(
        known_tags={"V-730", "PSV-730A", "LCV-730", "PI-730A"},
        known_lines={"4\"-HC-730-1", "4\"-HC-730-2"},
    )


class TestIntentParsing:
    """Test intent pattern matching."""

    # Attribute lookup patterns
    @pytest.mark.parametrize(
        "query,expected_attr",
        [
            ("what is the design pressure of V-730?", "design_pressure"),
            ("design pressure of V-730", "design_pressure"),
            ("what's the design temperature of V-730?", "design_temperature"),
            ("temperature of V-730", None),  # Generic attribute
        ],
    )
    def test_attribute_lookup(
        self, parser: IntentParser, query: str, expected_attr: str | None
    ):
        result = parser.parse(query)
        assert result.intent == Intent.ATTRIBUTE_LOOKUP
        assert "v-730" in result.entity_raw.lower()
        if expected_attr:
            assert result.attribute == expected_attr

    # Upstream/downstream patterns
    @pytest.mark.parametrize(
        "query,intent",
        [
            ("what feeds V-730?", Intent.UPSTREAM_TRACE),
            ("what goes into V-730?", Intent.UPSTREAM_TRACE),
            ("what does V-730 feed?", Intent.DOWNSTREAM_TRACE),
            ("where does V-730 go?", Intent.DOWNSTREAM_TRACE),
        ],
    )
    def test_connection_queries(
        self, parser: IntentParser, query: str, intent: Intent
    ):
        result = parser.parse(query)
        assert result.intent == intent
        assert "v-730" in result.entity_raw.lower()

    # Instrument patterns
    @pytest.mark.parametrize(
        "query",
        [
            "instruments on V-730",
            "what instruments on V-730?",
            "list all instruments on V-730",
        ],
    )
    def test_instruments(self, parser: IntentParser, query: str):
        result = parser.parse(query)
        assert result.intent == Intent.INSTRUMENTS
        assert "v-730" in result.entity_raw.lower()

    # Equipment info patterns
    @pytest.mark.parametrize(
        "query",
        [
            "tell me about V-730",
            "describe V-730",
            "what is V-730?",
        ],
    )
    def test_equipment_info(self, parser: IntentParser, query: str):
        result = parser.parse(query)
        assert result.intent == Intent.EQUIPMENT_INFO
        assert "v-730" in result.entity_raw.lower()

    # Control loop patterns
    @pytest.mark.parametrize(
        "query",
        [
            "control loops on V-730",
            "loops on V-730",
            "how is level controlled on V-730?",
        ],
    )
    def test_control_loops(self, parser: IntentParser, query: str):
        result = parser.parse(query)
        assert result.intent == Intent.CONTROL_LOOPS
        assert "v-730" in result.entity_raw.lower()

    # Path finding patterns
    @pytest.mark.parametrize(
        "query",
        [
            "path from V-730 to PSV-730A",
            "find path from V-730 to PSV-730A",
            "how is V-730 connected to PSV-730A?",
            "connection between V-730 and PSV-730A",
        ],
    )
    def test_path_find(self, parser: IntentParser, query: str):
        result = parser.parse(query)
        assert result.intent == Intent.PATH_FIND
        assert result.entity_raw is not None
        assert result.entity_raw_2 is not None

    # Line query patterns
    @pytest.mark.parametrize(
        "query",
        [
            "lines on V-730",
            "lines connected to V-730",
            "piping on V-730",
        ],
    )
    def test_lines_for_equipment(self, parser: IntentParser, query: str):
        result = parser.parse(query)
        assert result.intent == Intent.LINES_FOR_EQUIPMENT
        assert "v-730" in result.entity_raw.lower()

    @pytest.mark.parametrize(
        "query",
        [
            "HC lines",
            "what HC piping?",
            "show all HC service lines",
        ],
    )
    def test_lines_by_service(self, parser: IntentParser, query: str):
        result = parser.parse(query)
        assert result.intent == Intent.LINES_BY_SERVICE
        assert "hc" in result.entity_raw.lower()


class TestSafetyIntents:
    """Test safety analysis intent patterns."""

    @pytest.mark.parametrize(
        "query",
        [
            "what protects V-730 from overpressure?",
            "overpressure protection for V-730",
            "relief valves on V-730",
            "safety valves for V-730",
            "PSVs on V-730",
            "what are the PSVs protecting V-730?",
        ],
    )
    def test_overpressure_protection(self, parser: IntentParser, query: str):
        result = parser.parse(query)
        assert result.intent == Intent.OVERPRESSURE_PROTECTION
        assert "v-730" in result.entity_raw.lower()

    @pytest.mark.parametrize(
        "query",
        [
            "relief path from V-730",
            "relief path for V-730",
            "where does V-730 relief go?",
        ],
    )
    def test_relief_path(self, parser: IntentParser, query: str):
        result = parser.parse(query)
        assert result.intent == Intent.RELIEF_PATH
        assert "v-730" in result.entity_raw.lower()

    @pytest.mark.parametrize(
        "query",
        [
            "what happens if LCV-730 fails?",
            "impact of LCV-730 failure",
            "failure impact of LCV-730",
        ],
    )
    def test_failure_impact(self, parser: IntentParser, query: str):
        result = parser.parse(query)
        assert result.intent == Intent.FAILURE_IMPACT
        assert "lcv-730" in result.entity_raw.lower()


class TestComplianceIntents:
    """Test compliance check intent patterns."""

    @pytest.fixture
    def compliance_parser(self) -> IntentParser:
        """Parser without known tags for compliance queries."""
        return IntentParser()

    @pytest.mark.parametrize(
        "query",
        [
            "do all vessels have relief?",
            "do vessels have pressure relief?",
            "do all vessels have PSVs?",
            "check relief compliance",
        ],
    )
    def test_compliance_relief(
        self, compliance_parser: IntentParser, query: str
    ):
        result = compliance_parser.parse(query)
        assert result.intent == Intent.COMPLIANCE_RELIEF

    @pytest.mark.parametrize(
        "query",
        [
            "unprotected vessels",
            "unprotected equipment",
            "equipment without protection",
            "what vessels lack relief?",
        ],
    )
    def test_unprotected_equipment(
        self, compliance_parser: IntentParser, query: str
    ):
        result = compliance_parser.parse(query)
        assert result.intent == Intent.UNPROTECTED_EQUIPMENT

    @pytest.mark.parametrize(
        "query",
        [
            "instruments without redundancy",
            "sensors without redundancy",
            "single point of failure analysis",
            "redundancy check",
        ],
    )
    def test_compliance_redundancy(
        self, compliance_parser: IntentParser, query: str
    ):
        result = compliance_parser.parse(query)
        assert result.intent == Intent.COMPLIANCE_REDUNDANCY


