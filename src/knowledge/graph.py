"""P&ID Knowledge Graph - equipment indexing and graph traversal."""

import json
from pathlib import Path

from src.config import get_config

from .schema import Connection, ControlLoop, Drawing, Equipment, Line


class PIDGraph:
    """Knowledge graph for P&ID data."""

    def __init__(self):
        self.drawings: dict[str, Drawing] = {}
        self.equipment_index: dict[str, Equipment] = {}  # tag -> equipment
        self.alias_index: dict[str, str] = {}  # name -> tag
        self.outgoing: dict[str, list[Connection]] = {}  # tag -> connections from
        self.incoming: dict[str, list[Connection]] = {}  # tag -> connections to
        self.line_index: dict[str, Line] = {}  # line_number -> line
        self.equipment_lines: dict[str, list[Line]] = {}  # equipment_tag -> lines connected
        self.service_lines: dict[str, list[Line]] = {}  # service_code -> lines

    def load_from_dir(self, extractions_dir: str) -> None:
        """Load all extraction files from directory."""
        path = Path(extractions_dir)
        if not path.exists():
            print(f"Warning: Directory not found: {extractions_dir}")
            return

        for json_file in path.glob("*.json"):
            with open(json_file) as f:
                data = json.load(f)
            self.add_drawing(Drawing.from_dict(data))

        line_count = len(self.line_index)
        print(f"Loaded {len(self.drawings)} drawings, {len(self.equipment_index)} equipment, {line_count} lines")

    def add_drawing(self, drawing: Drawing) -> None:
        """Add a drawing to the graph."""
        self.drawings[drawing.drawing_id] = drawing

        # Index equipment
        for equip in drawing.equipment:
            equip.drawing_id = drawing.drawing_id
            self.equipment_index[equip.tag] = equip

            # Build alias index
            self.alias_index[equip.tag.lower()] = equip.tag
            for name in equip.names:
                self.alias_index[name.lower()] = equip.tag

        # Index connections
        for conn in drawing.connections:
            self.outgoing.setdefault(conn.from_tag, []).append(conn)
            self.incoming.setdefault(conn.to_tag, []).append(conn)

        # Index lines
        for line in drawing.lines:
            line.drawing_id = drawing.drawing_id
            self.line_index[line.line_number] = line

            # Index by service
            if line.service:
                self.service_lines.setdefault(line.service.upper(), []).append(line)

            # Index by connected equipment
            if line.from_equipment:
                self.equipment_lines.setdefault(line.from_equipment, []).append(line)
            if line.to_equipment:
                self.equipment_lines.setdefault(line.to_equipment, []).append(line)

    def resolve_tag(self, query_term: str) -> str | None:
        """Resolve a query term to an equipment tag."""
        term_lower = query_term.lower().strip()

        # Exact tag match
        if term_lower.upper() in self.equipment_index:
            return term_lower.upper()

        # Alias match
        if term_lower in self.alias_index:
            return self.alias_index[term_lower]

        # Partial match
        for alias, tag in self.alias_index.items():
            if term_lower in alias or alias in term_lower:
                return tag

        return None

    def get_equipment(self, tag: str) -> Equipment | None:
        """Get equipment by tag."""
        return self.equipment_index.get(tag)

    def get_attribute(self, tag: str, attribute: str) -> str | None:
        """Get a specific attribute of equipment."""
        equip = self.get_equipment(tag)
        if not equip:
            return None

        # Normalize attribute name
        attr_lower = attribute.lower().replace(" ", "_")

        # Try exact match
        if attr_lower in equip.attributes:
            return equip.attributes[attr_lower]

        # Try partial match
        for key, value in equip.attributes.items():
            if attr_lower in key.lower() or key.lower() in attr_lower:
                return value

        return None

    def get_upstream(self, tag: str) -> list[Connection]:
        """Get connections feeding into this equipment."""
        return self.incoming.get(tag, [])

    def get_downstream(self, tag: str) -> list[Connection]:
        """Get connections from this equipment."""
        return self.outgoing.get(tag, [])

    def get_connections(self, tag: str, direction: str = "all") -> list[Connection]:
        """Get connections for equipment."""
        if direction == "incoming":
            return self.get_upstream(tag)
        elif direction == "outgoing":
            return self.get_downstream(tag)
        else:
            return self.get_upstream(tag) + self.get_downstream(tag)

    def get_instruments(self, tag: str) -> list[Equipment]:
        """Get instruments connected to equipment."""
        connections = self.get_connections(tag, direction="all")
        instruments = []

        for conn in connections:
            if conn.type == "instrument":
                other_tag = conn.to_tag if conn.from_tag == tag else conn.from_tag
                other_equip = self.get_equipment(other_tag)
                if other_equip and other_equip.type == "instrument":
                    instruments.append(other_equip)

        return instruments

    def suggest_tags(self, term: str, limit: int = 5) -> list[str]:
        """Suggest similar equipment tags."""
        term_lower = term.lower()
        suggestions = []

        for tag in self.equipment_index:
            if any(c in tag.lower() for c in term_lower if c.isalnum()):
                suggestions.append(tag)

        return suggestions[:limit]

    def detect_control_loops(self) -> list[ControlLoop]:
        """Detect control loops: sensor → controller → valve patterns.

        Handles both explicit controllers (LC, PC, etc.) and implicit patterns
        where indicator/transmitter connects directly to control valve (DCS-based).
        """
        loops: list[ControlLoop] = []
        config = get_config()
        variable_map = config.isa.variables
        seen_loops: set[str] = set()  # Avoid duplicates

        # Method 1: Explicit controllers (xC-### pattern)
        controllers = [
            e for e in self.equipment_index.values()
            if len(e.tag) >= 2 and e.tag[1:2] == "C" and e.type == "instrument"
        ]

        for controller in controllers:
            variable_letter = controller.tag[0]
            variable = variable_map.get(variable_letter, "unknown")

            parts = controller.tag.split("-")
            if len(parts) < 2:
                continue
            base_number = parts[1].rstrip("ABCDEFGH")  # Remove suffix

            # Find sensor and valve
            sensor_tag = f"{variable_letter}T-{base_number}"
            sensor = self.get_equipment(sensor_tag)
            valve_tag = f"{variable_letter}CV-{base_number}"
            valve = self.get_equipment(valve_tag)

            # Find controlled equipment
            controlled = self._find_controlled_equipment(controller.tag, sensor_tag)

            if sensor and valve:
                loop_id = f"{variable_letter}C-{base_number}"
                if loop_id not in seen_loops:
                    seen_loops.add(loop_id)
                    loops.append(ControlLoop(
                        loop_id=loop_id,
                        variable=variable,
                        sensor_tag=sensor.tag,
                        controller_tag=controller.tag,
                        valve_tag=valve.tag,
                        controlled_equipment=controlled or "",
                    ))

        # Method 2: Implicit controllers via "control" relation connections
        # Pattern: xI/xT → xCV (indicator/transmitter directly to control valve)
        for conn in self._all_connections():
            if conn.relation != "control":
                continue

            from_equip = self.get_equipment(conn.from_tag)
            to_equip = self.get_equipment(conn.to_tag)
            if not from_equip or not to_equip:
                continue

            # Check if it's sensor → valve pattern
            from_tag = from_equip.tag
            to_tag = to_equip.tag

            # Sensor should be xI or xT, valve should be xCV or xV
            if len(from_tag) < 2 or len(to_tag) < 2:
                continue

            from_func = from_tag[1:2]
            to_func = to_tag[1:3] if len(to_tag) >= 3 else to_tag[1:2]

            if from_func in ("I", "T") and ("CV" in to_func or to_func == "V"):
                variable_letter = from_tag[0]
                variable = variable_map.get(variable_letter, "unknown")

                # Extract base number
                from_parts = from_tag.split("-")
                base_number = from_parts[1].rstrip("ABCDEFGH") if len(from_parts) > 1 else ""

                loop_id = f"{variable_letter}-{base_number}-implicit"
                if loop_id in seen_loops:
                    continue
                seen_loops.add(loop_id)

                # Find controlled equipment (what the sensor measures)
                controlled = self._find_controlled_equipment(from_tag, from_tag)

                loops.append(ControlLoop(
                    loop_id=loop_id,
                    variable=variable,
                    sensor_tag=from_tag,
                    controller_tag="DCS",  # Implicit controller
                    valve_tag=to_tag,
                    controlled_equipment=controlled or "",
                ))

        # Method 3: Match sensors to valves by tag number pattern
        # Pattern: LI-730 and LCV-730 = level control loop
        control_valves = [
            e for e in self.equipment_index.values()
            if "CV" in e.tag or "CV" in e.type.upper()
        ]

        for valve in control_valves:
            parts = valve.tag.split("-")
            if len(parts) < 2:
                continue

            # Extract variable letter and base number
            valve_prefix = parts[0]  # e.g., "LCV"
            if len(valve_prefix) < 2:
                continue
            variable_letter = valve_prefix[0]
            base_number = parts[1].rstrip("ABCDEFGH")

            variable = variable_map.get(variable_letter, "unknown")
            loop_id = f"{variable_letter}-{base_number}"

            if loop_id in seen_loops:
                continue

            # Find matching sensor (xI-### or xT-###)
            sensor = None
            for suffix in ["I", "T"]:
                for tag_suffix in ["", "A", "B"]:
                    sensor_tag = f"{variable_letter}{suffix}-{base_number}{tag_suffix}"
                    sensor = self.get_equipment(sensor_tag)
                    if sensor:
                        break
                if sensor:
                    break

            if sensor:
                seen_loops.add(loop_id)
                controlled = self._find_controlled_equipment(sensor.tag, sensor.tag)
                loops.append(ControlLoop(
                    loop_id=loop_id,
                    variable=variable,
                    sensor_tag=sensor.tag,
                    controller_tag="DCS",
                    valve_tag=valve.tag,
                    controlled_equipment=controlled or "",
                ))

        return loops

    def _find_controlled_equipment(self, controller_tag: str, sensor_tag: str) -> str | None:
        """Find the equipment being controlled/measured."""
        # Check incoming connections to sensor
        for conn in self.incoming.get(sensor_tag, []):
            if conn.type == "instrument" and conn.relation == "measurement":
                return conn.from_tag
        # Check what the sensor is measuring
        for conn in self.incoming.get(controller_tag, []):
            src = self.get_equipment(conn.from_tag)
            if src and src.type in ("vessel", "tank", "drum", "reactor", "pump"):
                return src.tag
        return None

    def _all_connections(self):
        """Iterate all connections in the graph."""
        for connections in self.outgoing.values():
            yield from connections

    def find_path(self, from_tag: str, to_tag: str, max_depth: int = 10) -> list[str] | None:
        """Find path between two equipment tags using BFS."""
        if from_tag not in self.equipment_index or to_tag not in self.equipment_index:
            return None

        if from_tag == to_tag:
            return [from_tag]

        visited: set[str] = set()
        queue: list[tuple[str, list[str]]] = [(from_tag, [from_tag])]

        while queue and len(visited) < max_depth * len(self.equipment_index):
            current, path = queue.pop(0)

            if current in visited:
                continue
            visited.add(current)

            # Get all neighbors (both directions)
            neighbors: set[str] = set()
            for conn in self.outgoing.get(current, []):
                neighbors.add(conn.to_tag)
            for conn in self.incoming.get(current, []):
                neighbors.add(conn.from_tag)

            for neighbor in neighbors:
                if neighbor == to_tag:
                    return path + [neighbor]
                if neighbor not in visited:
                    queue.append((neighbor, path + [neighbor]))

        return None

    def get_related_equipment(self, tag: str, depth: int = 2) -> list[Equipment]:
        """Get all equipment within N hops of the given tag."""
        if tag not in self.equipment_index:
            return []

        visited: set[str] = {tag}
        current_level: set[str] = {tag}

        for _ in range(depth):
            next_level: set[str] = set()
            for current in current_level:
                for conn in self.outgoing.get(current, []):
                    if conn.to_tag not in visited:
                        next_level.add(conn.to_tag)
                        visited.add(conn.to_tag)
                for conn in self.incoming.get(current, []):
                    if conn.from_tag not in visited:
                        next_level.add(conn.from_tag)
                        visited.add(conn.from_tag)
            current_level = next_level

        visited.discard(tag)  # Remove the starting tag
        return [self.equipment_index[t] for t in visited if t in self.equipment_index]

    # Line-related methods

    def get_line(self, line_number: str) -> Line | None:
        """Get a line by its line number."""
        # Try exact match
        if line_number in self.line_index:
            return self.line_index[line_number]

        # Try case-insensitive match
        line_upper = line_number.upper()
        for ln, line in self.line_index.items():
            if ln.upper() == line_upper:
                return line

        return None

    def get_lines_for_equipment(self, tag: str) -> list[Line]:
        """Get all lines connected to an equipment tag."""
        return self.equipment_lines.get(tag, [])

    def get_lines_by_service(self, service: str) -> list[Line]:
        """Get all lines with a specific service code."""
        return self.service_lines.get(service.upper(), [])

    def get_lines_by_size(self, size: str) -> list[Line]:
        """Get all lines with a specific size."""
        size_normalized = size.replace('"', "").replace("'", "").strip()
        return [
            line
            for line in self.line_index.values()
            if line.size.replace('"', "").replace("'", "").strip() == size_normalized
        ]

    def resolve_line(self, query_term: str) -> str | None:
        """Resolve a query term to a line number."""
        # Try direct lookup
        if query_term in self.line_index:
            return query_term

        # Try case-insensitive
        term_upper = query_term.upper()
        for line_num in self.line_index:
            if line_num.upper() == term_upper:
                return line_num

        # Try partial match
        for line_num in self.line_index:
            if term_upper in line_num.upper():
                return line_num

        return None

    def get_all_services(self) -> list[str]:
        """Get all unique service codes."""
        return sorted(self.service_lines.keys())

    def get_all_lines(self) -> list[Line]:
        """Get all lines in the graph."""
        return list(self.line_index.values())

    # Safety analysis methods

    def get_relief_devices(self, tag: str) -> list[Equipment]:
        """Get pressure relief devices (PSVs, PRVs) protecting equipment."""
        relief_devices = []

        # Find connections with relief relation
        for conn in self.outgoing.get(tag, []):
            if conn.relation == "relief":
                device = self.get_equipment(conn.to_tag)
                if device:
                    relief_devices.append(device)

        # Also check for PSV tags connected to this equipment
        for conn in self.get_connections(tag, direction="all"):
            other_tag = conn.to_tag if conn.from_tag == tag else conn.from_tag
            # PSV = Pressure Safety Valve, PRV = Pressure Relief Valve
            if other_tag.startswith(("PSV", "PRV", "RV")):
                device = self.get_equipment(other_tag)
                if device and device not in relief_devices:
                    relief_devices.append(device)

        return relief_devices

    def get_relief_path(self, tag: str) -> list[dict]:
        """Trace relief path from equipment through PSVs to destination."""
        paths = []
        relief_devices = self.get_relief_devices(tag)

        for device in relief_devices:
            path_info: dict = {
                "from_equipment": tag,
                "relief_device": device.tag,
                "set_pressure": device.attributes.get("set_pressure", "unknown"),
                "path": [tag, device.tag],
                "destination": None,
                "line_number": None,
            }

            # Trace from relief device to destination
            for conn in self.outgoing.get(device.tag, []):
                path_info["destination"] = conn.to_tag
                path_info["path"].append(conn.to_tag)
                if conn.line_number:
                    path_info["line_number"] = conn.line_number

                # Try to find the line for more details
                if conn.line_number:
                    line = self.get_line(conn.line_number)
                    if line and line.to_equipment:
                        path_info["destination"] = line.to_equipment
                        if line.to_equipment not in path_info["path"]:
                            path_info["path"].append(line.to_equipment)

            paths.append(path_info)

        return paths

    def analyze_failure_impact(self, tag: str) -> dict:
        """Analyze impact if an instrument/equipment fails."""
        equip = self.get_equipment(tag)
        if not equip:
            return {"error": f"Equipment {tag} not found"}

        impact: dict = {
            "failed_equipment": tag,
            "type": equip.type,
            "direct_impacts": [],
            "control_loop_impacts": [],
            "safety_impacts": [],
        }

        # Check if this is part of a control loop
        loops = self.detect_control_loops()
        for loop in loops:
            if tag in (loop.sensor_tag, loop.controller_tag, loop.valve_tag):
                loop_impact = {
                    "loop": loop.loop_id,
                    "variable": loop.variable,
                    "controlled_equipment": loop.controlled_equipment,
                }

                if tag == loop.sensor_tag:
                    loop_impact["effect"] = f"{loop.controller_tag} loses measurement signal"
                    loop_impact["consequence"] = (
                        f"{loop.valve_tag} fails to current position, {loop.variable} control lost"
                    )
                elif tag == loop.controller_tag:
                    loop_impact["effect"] = f"No control output to {loop.valve_tag}"
                    loop_impact["consequence"] = (
                        f"{loop.valve_tag} fails to current position, {loop.variable} control lost"
                    )
                elif tag == loop.valve_tag:
                    loop_impact["effect"] = f"Cannot regulate {loop.variable}"
                    loop_impact["consequence"] = f"{loop.variable} uncontrolled on {loop.controlled_equipment}"

                impact["control_loop_impacts"].append(loop_impact)

        # Check direct downstream impacts
        for conn in self.outgoing.get(tag, []):
            downstream = self.get_equipment(conn.to_tag)
            if downstream:
                impact["direct_impacts"].append(
                    {
                        "equipment": conn.to_tag,
                        "relation": conn.relation,
                        "effect": f"Loss of {conn.relation} to {conn.to_tag}",
                    }
                )

        # Check if this is a safety device
        if tag.startswith(("PSV", "PRV", "LSH", "LSL", "PSH", "PSL", "TSH", "TSL")):
            # Find what this device protects
            for conn in self.incoming.get(tag, []):
                if conn.relation in ("relief", "measurement"):
                    impact["safety_impacts"].append(
                        {
                            "protected_equipment": conn.from_tag,
                            "effect": f"Loss of protection for {conn.from_tag}",
                            "severity": "HIGH" if tag.startswith("PSV") else "MEDIUM",
                        }
                    )

        return impact

    # Compliance check methods

    def check_relief_compliance(self) -> dict:
        """Check if all vessels/tanks have pressure relief devices."""
        results: dict = {
            "compliant": [],
            "non_compliant": [],
            "summary": "",
        }

        # Find all vessels and tanks
        pressure_vessels = [
            equip for equip in self.equipment_index.values()
            if equip.type in ("vessel", "tank", "drum", "reactor")
        ]

        for vessel in pressure_vessels:
            relief_devices = self.get_relief_devices(vessel.tag)
            if relief_devices:
                device_info = []
                for device in relief_devices:
                    set_pressure = device.attributes.get("set_pressure", "N/A")
                    device_info.append({"tag": device.tag, "set_pressure": set_pressure})
                results["compliant"].append({
                    "equipment": vessel.tag,
                    "type": vessel.type,
                    "relief_devices": device_info,
                })
            else:
                results["non_compliant"].append({
                    "equipment": vessel.tag,
                    "type": vessel.type,
                    "issue": "No relief device found",
                })

        total = len(pressure_vessels)
        compliant = len(results["compliant"])
        results["summary"] = f"{compliant}/{total} vessels have pressure relief"

        return results

    def get_unprotected_equipment(self) -> list[Equipment]:
        """Get vessels/tanks without pressure relief devices."""
        unprotected = []

        pressure_vessels = [
            equip for equip in self.equipment_index.values()
            if equip.type in ("vessel", "tank", "drum", "reactor")
        ]

        for vessel in pressure_vessels:
            relief_devices = self.get_relief_devices(vessel.tag)
            if not relief_devices:
                unprotected.append(vessel)

        return unprotected

    def check_redundancy(self) -> dict:
        """Check for instruments without redundancy (single point of failure)."""
        results: dict = {
            "redundant": [],
            "single_point": [],
            "summary": "",
        }

        # Group instruments by type and associated equipment
        instrument_groups: dict[tuple[str, str], list[Equipment]] = {}

        for equip in self.equipment_index.values():
            if equip.type != "instrument":
                continue

            # Extract instrument type (first 2-3 letters before hyphen)
            tag_parts = equip.tag.split("-")
            if not tag_parts:
                continue

            inst_type = tag_parts[0]  # e.g., "LT", "PI", "PSV"

            # Find what equipment this instrument is connected to
            connected_to = None
            for conn in self.incoming.get(equip.tag, []):
                if conn.type == "process" or conn.relation == "measurement":
                    connected_to = conn.from_tag
                    break

            if connected_to:
                key = (inst_type, connected_to)
                instrument_groups.setdefault(key, []).append(equip)

        # Check for single vs redundant instruments
        for (inst_type, connected_to), instruments in instrument_groups.items():
            info = {
                "type": inst_type,
                "equipment": connected_to,
                "instruments": [i.tag for i in instruments],
                "count": len(instruments),
            }

            if len(instruments) > 1:
                results["redundant"].append(info)
            else:
                # Critical instruments that should have redundancy
                critical_types = ("LT", "PT", "TT", "FT")  # Transmitters
                if inst_type in critical_types:
                    info["issue"] = f"Single {inst_type} - no redundancy"
                    results["single_point"].append(info)

        total_critical = len(results["redundant"]) + len(results["single_point"])
        redundant = len(results["redundant"])
        results["summary"] = f"{redundant}/{total_critical} critical instruments have redundancy"

        return results
