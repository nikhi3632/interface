"""Data schemas for P&ID knowledge representation."""

from dataclasses import dataclass, field


@dataclass
class ControlLoop:
    """A control loop: sensor → controller → valve."""

    loop_id: str  # e.g., "LC-730" (controller tag)
    variable: str  # e.g., "level", "pressure", "temperature", "flow"
    sensor_tag: str  # e.g., "LT-730"
    controller_tag: str  # e.g., "LC-730"
    valve_tag: str  # e.g., "LCV-730"
    controlled_equipment: str  # e.g., "V-730"

    def to_dict(self) -> dict:
        return {
            "loop_id": self.loop_id,
            "variable": self.variable,
            "sensor": self.sensor_tag,
            "controller": self.controller_tag,
            "valve": self.valve_tag,
            "controlled_equipment": self.controlled_equipment,
        }


@dataclass
class Equipment:
    """Equipment or instrument in a P&ID."""

    tag: str
    type: str
    names: list[str] = field(default_factory=list)
    attributes: dict[str, str] = field(default_factory=dict)
    confidence: float = 0.9
    drawing_id: str = ""

    @classmethod
    def from_dict(cls, data: dict, drawing_id: str = "") -> Equipment:
        return cls(
            tag=data["tag"],
            type=data.get("type", "unknown"),
            names=data.get("names", []),
            attributes=data.get("attributes", {}),
            confidence=data.get("confidence", 0.9),
            drawing_id=drawing_id,
        )

    def to_dict(self) -> dict:
        return {
            "tag": self.tag,
            "type": self.type,
            "names": self.names,
            "attributes": self.attributes,
            "confidence": self.confidence,
        }


@dataclass
class Connection:
    """Connection between equipment in a P&ID."""

    from_tag: str
    to_tag: str
    type: str  # process, instrument, electrical, pneumatic
    relation: str  # inlet, outlet, relief, measurement, control
    line_number: str = ""  # Associated line number if process connection
    confidence: float = 0.9

    @classmethod
    def from_dict(cls, data: dict) -> Connection:
        return cls(
            from_tag=data["from"],
            to_tag=data["to"],
            type=data.get("type", "process"),
            relation=data.get("relation", ""),
            line_number=data.get("line_number", ""),
            confidence=data.get("confidence", 0.9),
        )

    def to_dict(self) -> dict:
        result = {
            "from": self.from_tag,
            "to": self.to_tag,
            "type": self.type,
            "relation": self.relation,
            "confidence": self.confidence,
        }
        if self.line_number:
            result["line_number"] = self.line_number
        return result


@dataclass
class Line:
    """A process line/pipe in a P&ID."""

    line_number: str  # e.g., "4"-HC-101", "2"-CW-205"
    size: str = ""  # e.g., "4"", "2"", "6""
    service: str = ""  # e.g., "HC" (hydrocarbon), "CW" (cooling water), "ST" (steam)
    spec: str = ""  # Pipe specification/class, e.g., "A1", "B2"
    insulation: str = ""  # Insulation code, e.g., "H" (hot), "C" (cold), "P" (personnel protection)
    from_equipment: str = ""  # Source equipment tag
    to_equipment: str = ""  # Destination equipment tag
    from_drawing: str = ""  # "From Drawing X" reference
    to_drawing: str = ""  # "To Drawing X" reference
    confidence: float = 0.9
    drawing_id: str = ""

    @classmethod
    def from_dict(cls, data: dict, drawing_id: str = "") -> Line:
        return cls(
            line_number=data["line_number"],
            size=data.get("size", ""),
            service=data.get("service", ""),
            spec=data.get("spec", ""),
            insulation=data.get("insulation", ""),
            from_equipment=data.get("from_equipment", ""),
            to_equipment=data.get("to_equipment", ""),
            from_drawing=data.get("from_drawing", ""),
            to_drawing=data.get("to_drawing", ""),
            confidence=data.get("confidence", 0.9),
            drawing_id=drawing_id,
        )

    def to_dict(self) -> dict:
        result: dict[str, str | float] = {"line_number": self.line_number}
        if self.size:
            result["size"] = self.size
        if self.service:
            result["service"] = self.service
        if self.spec:
            result["spec"] = self.spec
        if self.insulation:
            result["insulation"] = self.insulation
        if self.from_equipment:
            result["from_equipment"] = self.from_equipment
        if self.to_equipment:
            result["to_equipment"] = self.to_equipment
        if self.from_drawing:
            result["from_drawing"] = self.from_drawing
        if self.to_drawing:
            result["to_drawing"] = self.to_drawing
        result["confidence"] = self.confidence
        return result


@dataclass
class Drawing:
    """A P&ID drawing with equipment, connections, and lines."""

    drawing_id: str
    title: str = ""
    revision: str = ""
    equipment: list[Equipment] = field(default_factory=list)
    connections: list[Connection] = field(default_factory=list)
    lines: list[Line] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict) -> Drawing:
        drawing_id = data.get("drawing_id", "UNKNOWN")
        return cls(
            drawing_id=drawing_id,
            title=data.get("title", ""),
            revision=data.get("revision", ""),
            equipment=[Equipment.from_dict(e, drawing_id) for e in data.get("equipment", [])],
            connections=[Connection.from_dict(c) for c in data.get("connections", [])],
            lines=[Line.from_dict(ln, drawing_id) for ln in data.get("lines", [])],
        )

    def to_dict(self) -> dict:
        result = {
            "drawing_id": self.drawing_id,
            "title": self.title,
            "revision": self.revision,
            "equipment": [e.to_dict() for e in self.equipment],
            "connections": [c.to_dict() for c in self.connections],
        }
        if self.lines:
            result["lines"] = [ln.to_dict() for ln in self.lines]
        return result
