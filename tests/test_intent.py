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


class TestAttributeQueries:
    """Test attribute lookup intent patterns."""

    @pytest.mark.parametrize(
        "query,expected_attr",
        [
            ("what is the design pressure of V-730?", "design_pressure"),
            ("design pressure of V-730", "design_pressure"),
            ("design temperature of V-730", "design_temperature"),
            ("operating pressure of V-730", "operating_pressure"),
            ("operating temp of V-730", "operating_temperature"),
            ("set pressure of PSV-730A", "set_pressure"),
            ("V-730 capacity", "capacity"),
            ("flow rate for V-730", "flow_rate"),
        ],
    )
    def test_attribute_lookup(self, parser: IntentParser, query: str, expected_attr: str):
        result = parser.parse(query)
        assert result.intent == Intent.ATTRIBUTE_LOOKUP, f"Wrong intent for: {query}"
        assert result.attribute == expected_attr, f"Wrong attr for: {query}"

    def test_generic_attribute(self, parser: IntentParser):
        """Generic attribute queries should still work."""
        result = parser.parse("pressure of V-730")
        assert result.intent == Intent.ATTRIBUTE_LOOKUP
        assert "v-730" in result.entity_raw.lower()


class TestConnectionQueries:
    """Test upstream/downstream connection queries."""

    @pytest.mark.parametrize(
        "query,intent",
        [
            ("what feeds V-730?", Intent.UPSTREAM_TRACE),
            ("what goes into V-730?", Intent.UPSTREAM_TRACE),
            ("V-730 inlet source", Intent.UPSTREAM_TRACE),
            ("V-730 upstream", Intent.UPSTREAM_TRACE),
            ("what comes before V-730?", Intent.UPSTREAM_TRACE),
            ("where does V-730 go?", Intent.DOWNSTREAM_TRACE),
            ("V-730 outlet", Intent.DOWNSTREAM_TRACE),
            ("V-730 downstream", Intent.DOWNSTREAM_TRACE),
            ("where does V-730 discharge?", Intent.DOWNSTREAM_TRACE),
        ],
    )
    def test_connection_queries(self, parser: IntentParser, query: str, intent: Intent):
        result = parser.parse(query)
        assert result.intent == intent, f"Failed for: {query}"
        assert "v-730" in result.entity_raw.lower()


class TestInstrumentQueries:
    """Test instrument queries."""

    @pytest.mark.parametrize(
        "query",
        [
            "instruments on V-730",
            "what instruments on V-730?",
            "V-730 sensors",
            "transmitters on V-730",
            "show V-730 instrumentation",
        ],
    )
    def test_instruments(self, parser: IntentParser, query: str):
        result = parser.parse(query)
        assert result.intent == Intent.INSTRUMENTS, f"Failed for: {query}"
        assert "v-730" in result.entity_raw.lower()


class TestEquipmentInfoQueries:
    """Test equipment info queries."""

    @pytest.mark.parametrize(
        "query",
        [
            "tell me about V-730",
            "describe V-730",
            "V-730 info",
            "details about V-730",
        ],
    )
    def test_equipment_info(self, parser: IntentParser, query: str):
        result = parser.parse(query)
        assert result.intent == Intent.EQUIPMENT_INFO, f"Failed for: {query}"
        assert "v-730" in result.entity_raw.lower()


class TestControlLoopQueries:
    """Test control loop queries."""

    @pytest.mark.parametrize(
        "query",
        [
            "control loops on V-730",
            "loops on V-730",
            "how is level controlled on V-730?",
            "show me V-730 control loops",
            "V-730 level control",
            "what controls V-730?",
        ],
    )
    def test_control_loops(self, parser: IntentParser, query: str):
        result = parser.parse(query)
        assert result.intent == Intent.CONTROL_LOOPS, f"Failed for: {query}"
        assert "v-730" in result.entity_raw.lower()


class TestPathFindingQueries:
    """Test path finding queries."""

    @pytest.mark.parametrize(
        "query",
        [
            "path from V-730 to PSV-730A",
            "find path from V-730 to PSV-730A",
            "trace from V-730 to PSV-730A",
            "connection between V-730 and PSV-730A",
        ],
    )
    def test_path_find(self, parser: IntentParser, query: str):
        result = parser.parse(query)
        assert result.intent == Intent.PATH_FIND, f"Failed for: {query}"
        assert result.entity_raw is not None
        assert result.entity_raw_2 is not None


class TestLineQueries:
    """Test line queries."""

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
        assert result.intent == Intent.LINES_FOR_EQUIPMENT, f"Failed for: {query}"
        assert "v-730" in result.entity_raw.lower()

    @pytest.mark.parametrize(
        "query",
        [
            "HC lines",
            "show all HC lines",
            "CW service lines",
        ],
    )
    def test_lines_by_service(self, parser: IntentParser, query: str):
        result = parser.parse(query)
        assert result.intent == Intent.LINES_BY_SERVICE, f"Failed for: {query}"


class TestSafetyQueries:
    """Test safety analysis queries."""

    @pytest.mark.parametrize(
        "query",
        [
            "what protects V-730 from overpressure?",
            "overpressure protection for V-730",
            "PSV for V-730",
            "V-730 safety valve",
            "how is V-730 protected?",
        ],
    )
    def test_overpressure_protection(self, parser: IntentParser, query: str):
        result = parser.parse(query)
        assert result.intent == Intent.OVERPRESSURE_PROTECTION, f"Failed for: {query}"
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
        assert result.intent == Intent.RELIEF_PATH, f"Failed for: {query}"
        assert "v-730" in result.entity_raw.lower()

    @pytest.mark.parametrize(
        "query",
        [
            "what happens if LCV-730 fails?",
            "impact of LCV-730 failure",
            "failure impact of LCV-730",
            "LCV-730 failure consequences",
            "what if LCV-730 breaks?",
        ],
    )
    def test_failure_impact(self, parser: IntentParser, query: str):
        result = parser.parse(query)
        assert result.intent == Intent.FAILURE_IMPACT, f"Failed for: {query}"
        assert "lcv-730" in result.entity_raw.lower()


class TestComplianceQueries:
    """Test compliance check queries."""

    @pytest.fixture
    def compliance_parser(self) -> IntentParser:
        return IntentParser()

    @pytest.mark.parametrize(
        "query",
        [
            "do all vessels have relief?",
            "do all vessels have PSVs?",
            "check relief compliance",
            "all equipment protected?",
        ],
    )
    def test_compliance_relief(self, compliance_parser: IntentParser, query: str):
        result = compliance_parser.parse(query)
        assert result.intent == Intent.COMPLIANCE_RELIEF, f"Failed for: {query}"

    @pytest.mark.parametrize(
        "query",
        [
            "unprotected vessels",
            "unprotected equipment",
            "equipment without protection",
            "vessels lacking relief",
        ],
    )
    def test_unprotected_equipment(self, compliance_parser: IntentParser, query: str):
        result = compliance_parser.parse(query)
        assert result.intent == Intent.UNPROTECTED_EQUIPMENT, f"Failed for: {query}"

    @pytest.mark.parametrize(
        "query",
        [
            "instruments without redundancy",
            "sensors without redundancy",
            "redundancy check",
            "spof analysis",
        ],
    )
    def test_compliance_redundancy(self, compliance_parser: IntentParser, query: str):
        result = compliance_parser.parse(query)
        assert result.intent == Intent.COMPLIANCE_REDUNDANCY, f"Failed for: {query}"


class TestRelatedEquipment:
    """Test related equipment queries."""

    @pytest.mark.parametrize(
        "query",
        [
            "equipment related to V-730",
            "nearby equipment to V-730",
            "what's around V-730?",
        ],
    )
    def test_related_equipment(self, parser: IntentParser, query: str):
        result = parser.parse(query)
        assert result.intent == Intent.RELATED_EQUIPMENT, f"Failed for: {query}"


class TestEntityExtraction:
    """Test entity extraction from queries."""

    def test_known_tag_extraction(self, parser: IntentParser):
        result = parser.parse("describe V-730")
        assert result.entity_raw == "V-730"

    def test_unknown_tag_extraction(self):
        parser = IntentParser()  # No known tags
        result = parser.parse("describe E-101")
        assert result.entity_raw == "E-101"

    def test_case_insensitive(self, parser: IntentParser):
        result = parser.parse("describe v-730")
        assert result.entity_raw.upper() == "V-730"


class TestEdgeCases:
    """Test edge cases and fallbacks."""

    def test_unknown_query(self):
        parser = IntentParser()
        result = parser.parse("hello world")
        assert result.intent == Intent.UNKNOWN

    def test_entity_only_fallback(self, parser: IntentParser):
        """Query with just entity should fallback to EQUIPMENT_INFO."""
        result = parser.parse("V-730")
        assert result.intent == Intent.EQUIPMENT_INFO
        assert result.entity_raw == "V-730"

    def test_empty_query(self, parser: IntentParser):
        result = parser.parse("")
        assert result.intent == Intent.UNKNOWN

    def test_determinism(self, parser: IntentParser):
        """Same query should always give same result."""
        queries = [
            "design pressure of V-730",
            "what protects V-730?",
            "control loops on V-730",
        ]
        for query in queries:
            result1 = parser.parse(query)
            result2 = parser.parse(query)
            assert result1.intent == result2.intent
            assert result1.entity_raw == result2.entity_raw
            assert result1.attribute == result2.attribute
