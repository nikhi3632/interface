"""Tests for full query execution against extracted P&ID data."""

from src.knowledge import PIDGraph
from src.reasoning import QueryExecutor


class TestAttributeQueries:
    """Test attribute lookup queries."""

    def test_design_pressure(self, executor: QueryExecutor, graph: PIDGraph):
        # Find a vessel with design_pressure attribute
        vessel = next(
            (e for e in graph.equipment_index.values()
             if e.type == "vessel" and "design_pressure" in e.attributes),
            None
        )
        if not vessel:
            return  # Skip if no vessel with design_pressure

        result = executor.execute(f"design pressure of {vessel.tag}")
        assert result["success"] is True
        assert result["equipment"] == vessel.tag
        assert "PSIG" in result["answer"] or "psi" in result["answer"].lower()

    def test_design_temperature(self, executor: QueryExecutor, graph: PIDGraph):
        vessel = next(
            (e for e in graph.equipment_index.values()
             if e.type == "vessel" and "design_temperature" in e.attributes),
            None
        )
        if not vessel:
            return

        result = executor.execute(f"design temperature of {vessel.tag}")
        assert result["success"] is True
        assert "°F" in result["answer"] or "°C" in result["answer"]

    def test_generic_attribute(self, executor: QueryExecutor, graph: PIDGraph):
        # Test any available attribute
        for equip in graph.equipment_index.values():
            if equip.attributes:
                attr_name = list(equip.attributes.keys())[0]
                result = executor.execute(f"{attr_name} of {equip.tag}")
                assert result["success"] is True
                return
        # No equipment with attributes found


class TestConnectionQueries:
    """Test upstream/downstream trace queries."""

    def test_upstream(self, executor: QueryExecutor, graph: PIDGraph):
        # Find equipment with incoming connections
        for tag in graph.incoming:
            if graph.incoming[tag]:
                result = executor.execute(f"what feeds {tag}?")
                assert result["success"] is True
                assert len(result["connections"]) > 0
                return

    def test_downstream(self, executor: QueryExecutor, graph: PIDGraph):
        # Find equipment (not lines) with outgoing connections
        for tag in graph.equipment_index:
            if tag in graph.outgoing and graph.outgoing[tag]:
                result = executor.execute(f"where does {tag} go?")
                assert result["success"] is True
                assert len(result["connections"]) > 0
                return


class TestInstrumentQueries:
    """Test instrument queries."""

    def test_instruments_on_equipment(self, executor: QueryExecutor, graph: PIDGraph):
        # Find a vessel
        vessel = next(
            (e for e in graph.equipment_index.values() if e.type == "vessel"),
            None
        )
        if not vessel:
            return

        result = executor.execute(f"instruments on {vessel.tag}")
        assert result["success"] is True
        # Result may have instruments or not depending on extraction


class TestEquipmentInfoQueries:
    """Test equipment info queries."""

    def test_describe_vessel(self, executor: QueryExecutor, graph: PIDGraph):
        vessel = next(
            (e for e in graph.equipment_index.values() if e.type == "vessel"),
            None
        )
        if not vessel:
            return

        result = executor.execute(f"describe {vessel.tag}")
        assert result["success"] is True
        assert vessel.tag in result["answer"]

    def test_describe_any_equipment(self, executor: QueryExecutor, graph: PIDGraph):
        if not graph.equipment_index:
            return
        tag = list(graph.equipment_index.keys())[0]
        result = executor.execute(f"what is {tag}?")
        assert result["success"] is True


class TestControlLoopQueries:
    """Test control loop queries."""

    def test_control_loops_query(self, executor: QueryExecutor, graph: PIDGraph):
        vessel = next(
            (e for e in graph.equipment_index.values() if e.type == "vessel"),
            None
        )
        if not vessel:
            return

        result = executor.execute(f"control loops on {vessel.tag}")
        assert result["success"] is True
        # May or may not find loops depending on extraction


class TestPathFindingQueries:
    """Test path finding queries."""

    def test_find_path_exists(self, executor: QueryExecutor, graph: PIDGraph):
        # Find two connected equipment (both must be in equipment_index)
        for from_tag in graph.equipment_index:
            if from_tag not in graph.outgoing:
                continue
            for conn in graph.outgoing[from_tag]:
                to_tag = conn.to_tag
                if to_tag in graph.equipment_index:
                    result = executor.execute(f"path from {from_tag} to {to_tag}")
                    assert result["success"] is True
                    assert "path" in result
                    return

    def test_path_query_format(self, executor: QueryExecutor, graph: PIDGraph):
        if len(graph.equipment_index) < 2:
            return
        tags = list(graph.equipment_index.keys())[:2]
        result = executor.execute(f"path from {tags[0]} to {tags[1]}")
        # May succeed or fail, but should return valid response
        assert "success" in result


class TestLineQueries:
    """Test line-related queries."""

    def test_lines_for_equipment(self, executor: QueryExecutor, graph: PIDGraph):
        # Find equipment with lines (must be valid equipment tag)
        for tag in graph.equipment_lines:
            if tag in graph.equipment_index and graph.equipment_lines[tag]:
                result = executor.execute(f"lines on {tag}")
                assert result["success"] is True
                assert len(result["lines"]) > 0
                return

    def test_lines_by_service(self, executor: QueryExecutor, graph: PIDGraph):
        # Test with actual services in the graph
        if not graph.service_lines:
            return
        service = list(graph.service_lines.keys())[0]
        result = executor.execute(f"{service} lines")
        assert result["success"] is True
        assert len(result["lines"]) > 0


class TestSafetyQueries:
    """Test safety analysis queries."""

    def test_overpressure_protection_query(self, executor: QueryExecutor, graph: PIDGraph):
        vessel = next(
            (e for e in graph.equipment_index.values() if e.type == "vessel"),
            None
        )
        if not vessel:
            return

        result = executor.execute(f"what protects {vessel.tag} from overpressure?")
        assert result["success"] is True
        # May or may not find relief devices

    def test_relief_path_query(self, executor: QueryExecutor, graph: PIDGraph):
        vessel = next(
            (e for e in graph.equipment_index.values() if e.type == "vessel"),
            None
        )
        if not vessel:
            return

        result = executor.execute(f"relief path from {vessel.tag}")
        assert result["success"] is True

    def test_failure_impact_query(self, executor: QueryExecutor, graph: PIDGraph):
        # Find a valve
        valve = next(
            (e for e in graph.equipment_index.values()
             if e.type == "valve" or "CV" in e.tag),
            None
        )
        if not valve:
            return

        result = executor.execute(f"what happens if {valve.tag} fails?")
        assert result["success"] is True


class TestComplianceQueries:
    """Test compliance check queries."""

    def test_relief_compliance_query(self, executor: QueryExecutor):
        result = executor.execute("do all vessels have relief?")
        assert result["success"] is True
        assert "results" in result

    def test_unprotected_equipment_query(self, executor: QueryExecutor):
        result = executor.execute("unprotected vessels")
        assert result["success"] is True
        assert "unprotected" in result

    def test_redundancy_check_query(self, executor: QueryExecutor):
        result = executor.execute("instruments without redundancy")
        assert result["success"] is True
        assert "results" in result


class TestEdgeCases:
    """Test edge cases and error handling."""

    def test_unknown_equipment(self, executor: QueryExecutor):
        result = executor.execute("design pressure of XYZ-999")
        assert result["success"] is False
        assert "suggestions" in result or "error" in result

    def test_case_insensitive(self, executor: QueryExecutor, graph: PIDGraph):
        if not graph.equipment_index:
            return
        tag = list(graph.equipment_index.keys())[0]
        result = executor.execute(f"DESCRIBE {tag.lower()}")
        assert result["success"] is True


class TestRelatedEquipment:
    """Test related equipment queries."""

    def test_related_to_equipment(self, executor: QueryExecutor, graph: PIDGraph):
        # Find equipment with connections (must be valid equipment tag)
        for tag in graph.equipment_index:
            if tag in graph.outgoing and graph.outgoing[tag]:
                result = executor.execute(f"related to {tag}")
                assert result["success"] is True
                return
