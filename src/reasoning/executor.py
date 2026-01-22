"""Query executor - deterministic query execution on P&ID graph."""

from src.knowledge import PIDGraph

from .intent import Intent, IntentParser, ParsedQuery


class QueryExecutor:
    """Execute queries against P&ID knowledge graph."""

    def __init__(self, graph: PIDGraph):
        self.graph = graph
        self.parser = IntentParser(
            known_tags=set(graph.equipment_index.keys()),
            known_lines=set(graph.line_index.keys()),
        )

    def execute(self, query: str) -> dict:
        """Execute a query and return results."""
        parsed = self.parser.parse(query)

        # Handle queries that don't need equipment resolution
        if parsed.intent == Intent.LINE_INFO:
            return self._handle_line_info(parsed)
        if parsed.intent == Intent.LINES_BY_SERVICE:
            return self._handle_lines_by_service(parsed)
        # Compliance queries (aggregate over all equipment)
        if parsed.intent == Intent.COMPLIANCE_RELIEF:
            return self._handle_compliance_relief()
        if parsed.intent == Intent.UNPROTECTED_EQUIPMENT:
            return self._handle_unprotected_equipment()
        if parsed.intent == Intent.COMPLIANCE_REDUNDANCY:
            return self._handle_compliance_redundancy()

        tag = self.graph.resolve_tag(parsed.entity_raw)

        if not tag and parsed.intent != Intent.UNKNOWN:
            return {
                "success": False,
                "error": f"Could not find equipment matching '{parsed.entity_raw}'",
                "suggestions": self.graph.suggest_tags(parsed.entity_raw),
            }

        if tag is None:
            return {
                "success": False,
                "intent": parsed.intent.value,
                "error": f"Could not understand query: {query}",
            }

        # Route to handler
        handlers = {
            Intent.ATTRIBUTE_LOOKUP: self._handle_attribute,
            Intent.UPSTREAM_TRACE: self._handle_upstream,
            Intent.DOWNSTREAM_TRACE: self._handle_downstream,
            Intent.INSTRUMENTS: self._handle_instruments,
            Intent.EQUIPMENT_INFO: self._handle_equipment_info,
            Intent.CONTROL_LOOPS: self._handle_control_loops,
            Intent.RELATED_EQUIPMENT: self._handle_related,
            Intent.LINES_FOR_EQUIPMENT: self._handle_lines_for_equipment,
            # Safety analysis
            Intent.OVERPRESSURE_PROTECTION: self._handle_overpressure_protection,
            Intent.RELIEF_PATH: self._handle_relief_path,
            Intent.FAILURE_IMPACT: self._handle_failure_impact,
        }

        # Path finding needs special handling (two tags)
        if parsed.intent == Intent.PATH_FIND:
            return self._handle_path_find(tag, parsed)

        handler = handlers.get(parsed.intent)
        if handler:
            return handler(tag, parsed)

        return {
            "success": False,
            "intent": parsed.intent.value,
            "error": f"Could not understand query: {query}",
        }

    def _handle_attribute(self, tag: str, parsed: ParsedQuery) -> dict:
        """Handle attribute lookup query."""
        attr_name = parsed.attribute or "design_pressure"
        value = self.graph.get_attribute(tag, attr_name)
        equip = self.graph.get_equipment(tag)

        if value:
            return {
                "success": True,
                "intent": parsed.intent.value,
                "answer": f"The {attr_name.replace('_', ' ')} of {tag} is {value}",
                "value": value,
                "equipment": tag,
                "attribute": attr_name,
                "drawing_id": equip.drawing_id if equip else None,
            }
        else:
            available = list(equip.attributes.keys()) if equip else []
            return {
                "success": False,
                "error": f"Attribute '{attr_name}' not found for {tag}",
                "available_attributes": available,
            }

    def _handle_upstream(self, tag: str, parsed: ParsedQuery) -> dict:
        """Handle upstream trace query."""
        connections = self.graph.get_upstream(tag)
        sources = [c.from_tag for c in connections]
        equip = self.graph.get_equipment(tag)

        return {
            "success": True,
            "intent": parsed.intent.value,
            "answer": f"{tag} is fed by: {', '.join(sources)}"
            if sources
            else f"No upstream connections found for {tag}",
            "connections": [c.to_dict() for c in connections],
            "equipment": tag,
            "drawing_id": equip.drawing_id if equip else None,
        }

    def _handle_downstream(self, tag: str, parsed: ParsedQuery) -> dict:
        """Handle downstream trace query."""
        connections = self.graph.get_downstream(tag)
        destinations = [c.to_tag for c in connections]
        equip = self.graph.get_equipment(tag)

        return {
            "success": True,
            "intent": parsed.intent.value,
            "answer": f"{tag} feeds: {', '.join(destinations)}"
            if destinations
            else f"No downstream connections found for {tag}",
            "connections": [c.to_dict() for c in connections],
            "equipment": tag,
            "drawing_id": equip.drawing_id if equip else None,
        }

    def _handle_instruments(self, tag: str, parsed: ParsedQuery) -> dict:
        """Handle instruments query."""
        instruments = self.graph.get_instruments(tag)
        inst_tags = [i.tag for i in instruments]
        equip = self.graph.get_equipment(tag)

        return {
            "success": True,
            "intent": parsed.intent.value,
            "answer": f"Instruments on {tag}: {', '.join(inst_tags)}"
            if inst_tags
            else f"No instruments found on {tag}",
            "instruments": [i.to_dict() for i in instruments],
            "equipment": tag,
            "drawing_id": equip.drawing_id if equip else None,
        }

    def _handle_equipment_info(self, tag: str, parsed: ParsedQuery) -> dict:
        """Handle equipment info query."""
        equip = self.graph.get_equipment(tag)
        if not equip:
            return {"success": False, "error": f"Equipment {tag} not found"}

        names = ", ".join(equip.names)
        attr_str = "; ".join(f"{k}: {v}" for k, v in equip.attributes.items())

        return {
            "success": True,
            "intent": parsed.intent.value,
            "answer": f"{tag} ({equip.type}): {names}. Attributes: {attr_str}"
            if attr_str
            else f"{tag} ({equip.type}): {names}",
            "equipment": equip.to_dict(),
            "drawing_id": equip.drawing_id,
        }

    def _handle_path_find(self, from_tag: str, parsed: ParsedQuery) -> dict:
        """Handle path finding query."""
        to_tag = self.graph.resolve_tag(parsed.entity_raw_2 or "")

        if not to_tag:
            return {
                "success": False,
                "error": f"Could not find equipment matching '{parsed.entity_raw_2}'",
                "suggestions": self.graph.suggest_tags(parsed.entity_raw_2 or ""),
            }

        path = self.graph.find_path(from_tag, to_tag)

        if path:
            return {
                "success": True,
                "intent": parsed.intent.value,
                "answer": f"Path from {from_tag} to {to_tag}: {' → '.join(path)}",
                "path": path,
                "from": from_tag,
                "to": to_tag,
            }
        else:
            return {
                "success": False,
                "intent": parsed.intent.value,
                "error": f"No path found between {from_tag} and {to_tag}",
            }

    def _handle_control_loops(self, tag: str, parsed: ParsedQuery) -> dict:
        """Handle control loop query."""
        equip = self.graph.get_equipment(tag)
        loops = self.graph.detect_control_loops()

        # Extract base number from tag (e.g., "730" from "V-730")
        tag_parts = tag.split("-")
        tag_number = tag_parts[1] if len(tag_parts) > 1 else ""

        # Filter loops related to this equipment
        related_loops = []
        for loop in loops:
            # Direct match
            if loop.controlled_equipment == tag:
                related_loops.append(loop)
            # Tag is part of the loop
            elif tag in (loop.sensor_tag, loop.controller_tag, loop.valve_tag):
                related_loops.append(loop)
            # Match by tag number (e.g., V-730 matches LI-730, LCV-730)
            elif tag_number and tag_number in loop.sensor_tag and tag_number in loop.valve_tag:
                related_loops.append(loop)

        if related_loops:
            loop_strs = [
                f"{loop.variable} loop ({loop.sensor_tag} → {loop.controller_tag} → {loop.valve_tag})"
                for loop in related_loops
            ]
            return {
                "success": True,
                "intent": parsed.intent.value,
                "answer": f"Control loops for {tag}: {'; '.join(loop_strs)}",
                "loops": [loop.to_dict() for loop in related_loops],
                "equipment": tag,
                "drawing_id": equip.drawing_id if equip else None,
            }
        else:
            return {
                "success": True,
                "intent": parsed.intent.value,
                "answer": f"No control loops found for {tag}",
                "loops": [],
                "equipment": tag,
            }

    def _handle_related(self, tag: str, parsed: ParsedQuery) -> dict:
        """Handle related equipment query."""
        equip = self.graph.get_equipment(tag)
        related = self.graph.get_related_equipment(tag, depth=2)
        related_tags = [e.tag for e in related]

        return {
            "success": True,
            "intent": parsed.intent.value,
            "answer": f"Equipment related to {tag}: {', '.join(related_tags)}"
            if related_tags
            else f"No related equipment found for {tag}",
            "related": [e.to_dict() for e in related],
            "equipment": tag,
            "drawing_id": equip.drawing_id if equip else None,
        }

    # Line-related handlers

    def _handle_line_info(self, parsed: ParsedQuery) -> dict:
        """Handle line info query."""
        line_number = self.graph.resolve_line(parsed.entity_raw)
        if not line_number:
            return {
                "success": False,
                "error": f"Line '{parsed.entity_raw}' not found",
            }

        line = self.graph.get_line(line_number)
        if not line:
            return {
                "success": False,
                "error": f"Line '{line_number}' not found",
            }

        # Build description
        parts = [line.line_number]
        if line.size:
            parts.append(f"Size: {line.size}")
        if line.service:
            parts.append(f"Service: {line.service}")
        if line.spec:
            parts.append(f"Spec: {line.spec}")
        if line.insulation:
            parts.append(f"Insulation: {line.insulation}")
        if line.from_equipment:
            parts.append(f"From: {line.from_equipment}")
        if line.to_equipment:
            parts.append(f"To: {line.to_equipment}")

        return {
            "success": True,
            "intent": parsed.intent.value,
            "answer": " | ".join(parts),
            "line": line.to_dict(),
            "drawing_id": line.drawing_id,
        }

    def _handle_lines_for_equipment(self, tag: str, parsed: ParsedQuery) -> dict:
        """Handle lines for equipment query."""
        equip = self.graph.get_equipment(tag)
        lines = self.graph.get_lines_for_equipment(tag)
        line_numbers = [ln.line_number for ln in lines]

        return {
            "success": True,
            "intent": parsed.intent.value,
            "answer": f"Lines connected to {tag}: {', '.join(line_numbers)}"
            if line_numbers
            else f"No lines found for {tag}",
            "lines": [ln.to_dict() for ln in lines],
            "equipment": tag,
            "drawing_id": equip.drawing_id if equip else None,
        }

    def _handle_lines_by_service(self, parsed: ParsedQuery) -> dict:
        """Handle lines by service query."""
        service = parsed.entity_raw.upper().strip()
        lines = self.graph.get_lines_by_service(service)

        if not lines:
            available = self.graph.get_all_services()
            return {
                "success": False,
                "error": f"No lines found with service '{service}'",
                "available_services": available,
            }

        line_numbers = [ln.line_number for ln in lines]
        return {
            "success": True,
            "intent": parsed.intent.value,
            "answer": f"{service} service lines: {', '.join(line_numbers)}",
            "lines": [ln.to_dict() for ln in lines],
            "service": service,
        }

    # Safety analysis handlers

    def _handle_overpressure_protection(self, tag: str, parsed: ParsedQuery) -> dict:
        """Handle overpressure protection query."""
        equip = self.graph.get_equipment(tag)
        relief_devices = self.graph.get_relief_devices(tag)

        if relief_devices:
            device_strs = []
            for device in relief_devices:
                set_pressure = device.attributes.get("set_pressure", "")
                if set_pressure:
                    device_strs.append(f"{device.tag} (set: {set_pressure})")
                else:
                    device_strs.append(device.tag)

            return {
                "success": True,
                "intent": parsed.intent.value,
                "answer": f"{tag} is protected by: {', '.join(device_strs)}",
                "relief_devices": [d.to_dict() for d in relief_devices],
                "equipment": tag,
                "drawing_id": equip.drawing_id if equip else None,
            }
        else:
            return {
                "success": True,
                "intent": parsed.intent.value,
                "answer": f"No relief devices found protecting {tag}",
                "relief_devices": [],
                "equipment": tag,
                "warning": "Equipment may lack overpressure protection",
            }

    def _handle_relief_path(self, tag: str, parsed: ParsedQuery) -> dict:
        """Handle relief path query."""
        equip = self.graph.get_equipment(tag)
        paths = self.graph.get_relief_path(tag)

        if paths:
            path_strs = []
            for path in paths:
                path_str = " → ".join(path["path"])
                if path["line_number"]:
                    path_str += f" (via {path['line_number']})"
                path_strs.append(path_str)

            return {
                "success": True,
                "intent": parsed.intent.value,
                "answer": f"Relief path from {tag}: {'; '.join(path_strs)}",
                "relief_paths": paths,
                "equipment": tag,
                "drawing_id": equip.drawing_id if equip else None,
            }
        else:
            return {
                "success": True,
                "intent": parsed.intent.value,
                "answer": f"No relief path found from {tag}",
                "relief_paths": [],
                "equipment": tag,
            }

    def _handle_failure_impact(self, tag: str, parsed: ParsedQuery) -> dict:
        """Handle failure impact analysis query."""
        equip = self.graph.get_equipment(tag)
        impact = self.graph.analyze_failure_impact(tag)

        if "error" in impact:
            return {
                "success": False,
                "error": impact["error"],
            }

        # Build human-readable answer
        answer_parts = [f"If {tag} fails:"]

        if impact["control_loop_impacts"]:
            for loop_impact in impact["control_loop_impacts"]:
                answer_parts.append(f"  • {loop_impact['effect']}")
                answer_parts.append(f"    → {loop_impact['consequence']}")

        if impact["safety_impacts"]:
            for safety_impact in impact["safety_impacts"]:
                answer_parts.append(f"  • {safety_impact['effect']} [{safety_impact['severity']}]")

        if impact["direct_impacts"] and not impact["control_loop_impacts"]:
            for direct in impact["direct_impacts"][:3]:  # Limit to first 3
                answer_parts.append(f"  • {direct['effect']}")

        if len(answer_parts) == 1:
            answer_parts.append("  • No significant downstream impact identified")

        return {
            "success": True,
            "intent": parsed.intent.value,
            "answer": "\n".join(answer_parts),
            "impact_analysis": impact,
            "equipment": tag,
            "drawing_id": equip.drawing_id if equip else None,
        }

    # Compliance check handlers

    def _handle_compliance_relief(self) -> dict:
        """Handle relief compliance check query."""
        results = self.graph.check_relief_compliance()

        answer_parts = ["Pressure Relief Compliance Check:"]

        for item in results["compliant"]:
            devices = ", ".join(
                f"{d['tag']} ({d['set_pressure']})" for d in item["relief_devices"]
            )
            answer_parts.append(f"  ✓ {item['equipment']}: {devices}")

        for item in results["non_compliant"]:
            answer_parts.append(f"  ✗ {item['equipment']}: {item['issue']}")

        answer_parts.append(f"\nSummary: {results['summary']}")

        return {
            "success": True,
            "intent": "COMPLIANCE_RELIEF",
            "answer": "\n".join(answer_parts),
            "results": results,
        }

    def _handle_unprotected_equipment(self) -> dict:
        """Handle unprotected equipment query."""
        unprotected = self.graph.get_unprotected_equipment()

        if unprotected:
            tags = [e.tag for e in unprotected]
            answer = f"Unprotected equipment (no relief devices): {', '.join(tags)}"
        else:
            answer = "All vessels have pressure relief protection"

        return {
            "success": True,
            "intent": "UNPROTECTED_EQUIPMENT",
            "answer": answer,
            "unprotected": [e.to_dict() for e in unprotected],
            "count": len(unprotected),
        }

    def _handle_compliance_redundancy(self) -> dict:
        """Handle redundancy compliance check query."""
        results = self.graph.check_redundancy()

        answer_parts = ["Instrument Redundancy Check:"]

        if results["single_point"]:
            answer_parts.append("\nSingle Point of Failure (no redundancy):")
            for item in results["single_point"]:
                answer_parts.append(
                    f"  ✗ {item['instruments'][0]} on {item['equipment']} - {item['issue']}"
                )

        if results["redundant"]:
            answer_parts.append("\nRedundant Instruments:")
            for item in results["redundant"]:
                answer_parts.append(
                    f"  ✓ {item['type']} on {item['equipment']}: {', '.join(item['instruments'])}"
                )

        answer_parts.append(f"\nSummary: {results['summary']}")

        return {
            "success": True,
            "intent": "COMPLIANCE_REDUNDANCY",
            "answer": "\n".join(answer_parts),
            "results": results,
        }
