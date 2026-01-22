"""Intent parsing for P&ID queries."""

import re
from dataclasses import dataclass
from enum import Enum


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
    # Safety analysis
    OVERPRESSURE_PROTECTION = "OVERPRESSURE_PROTECTION"
    RELIEF_PATH = "RELIEF_PATH"
    FAILURE_IMPACT = "FAILURE_IMPACT"
    # Compliance checks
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
    entity_raw_2: str | None = None  # For path queries (from entity_raw to entity_raw_2)


class IntentParser:
    """Parse natural language queries into structured intents."""

    PATTERNS: list[tuple[str, Intent, str | None]] = [
        # === COMPLIANCE (no entity extraction) ===
        (r"(?:do )?(?:all )?vessels? have (?:pressure )?relief\??$", Intent.COMPLIANCE_RELIEF, None),
        (r"(?:do )?(?:all )?vessels? have psvs?\??$", Intent.COMPLIANCE_RELIEF, None),
        (r"(?:do )?(?:all )?equipment have (?:overpressure )?protection\??$", Intent.COMPLIANCE_RELIEF, None),
        (r"(?:check )?relief (?:valve )?compliance\??$", Intent.COMPLIANCE_RELIEF, None),
        (r"unprotected (?:vessels?|equipment)\??$", Intent.UNPROTECTED_EQUIPMENT, None),
        (r"(?:what )?(?:equipment|vessels?) (?:lack|without|missing) (?:pressure )?(?:relief|protection)\??$", Intent.UNPROTECTED_EQUIPMENT, None),
        (r"(?:instruments?|sensors?) without redundancy\??$", Intent.COMPLIANCE_REDUNDANCY, None),
        (r"(?:single point of failure|spof) (?:instruments?|analysis)?\??$", Intent.COMPLIANCE_REDUNDANCY, None),
        (r"redundancy (?:check|analysis|report)\??$", Intent.COMPLIANCE_REDUNDANCY, None),
        # === SAFETY ANALYSIS ===
        (r"(?:what )?protects (.+?) (?:from )?(?:over)?pressure\??$", Intent.OVERPRESSURE_PROTECTION, None),
        (r"(?:over)?pressure protection (?:for |on )?(.+?)\??$", Intent.OVERPRESSURE_PROTECTION, None),
        (r"(?:relief|safety) (?:valves?|devices?) (?:on |for )?(.+?)\??$", Intent.OVERPRESSURE_PROTECTION, None),
        (r"(?:what )?(?:are )?(?:the )?(?:relief|safety) (?:valves?|devices?) (?:on |for )?(.+?)\??$", Intent.OVERPRESSURE_PROTECTION, None),
        (r"(?:what )?(?:are )?(?:the )?psvs? (?:on |for |protect(?:ing)? )?(.+?)\??$", Intent.OVERPRESSURE_PROTECTION, None),
        (r"relief path (?:from |for )?(.+?)\??$", Intent.RELIEF_PATH, None),
        (r"(?:where does )?(.+?) relief (?:go|path|route)\??$", Intent.RELIEF_PATH, None),
        (r"(?:what )?happens if (.+?) fails\??$", Intent.FAILURE_IMPACT, None),
        (r"(?:what(?:'s| is) )?(?:the )?impact (?:of |if )(.+?) (?:fails?|failure)\??$", Intent.FAILURE_IMPACT, None),
        (r"failure (?:impact|analysis|mode) (?:of |for )?(.+?)\??$", Intent.FAILURE_IMPACT, None),
        # === CONTROL LOOPS (before generic patterns) ===
        (r"(?:what )?(?:are )?(?:the )?control loops?(?: on| for| of)? (.+?)\??$", Intent.CONTROL_LOOPS, None),
        (r"(?:show |list )?(?:all )?loops?(?: on| for| of)? (.+?)\??$", Intent.CONTROL_LOOPS, None),
        (r"how is (?:level|pressure|temperature|flow) controlled (?:on |for )?(.+?)\??$", Intent.CONTROL_LOOPS, None),
        # === LINE QUERIES (before generic patterns) ===
        (r"(?:what )?(?:are )?(?:the )?lines? (?:on |at |for |connected to |of )?(.+?)\??$", Intent.LINES_FOR_EQUIPMENT, None),
        (r"(?:show |list )?(?:all )?(?:process )?lines? (?:on |at |for |connected to )(.+?)\??$", Intent.LINES_FOR_EQUIPMENT, None),
        (r"(?:what )?piping (?:on |at |for |connected to )?(.+?)\??$", Intent.LINES_FOR_EQUIPMENT, None),
        (r"(?:what )?(.+?) (?:lines|piping)\??$", Intent.LINES_BY_SERVICE, None),
        (r"(?:show |list )?(?:all )?(.+?) (?:service )?lines\??$", Intent.LINES_BY_SERVICE, None),
        # === CONNECTION QUERIES ===
        (r"what feeds (?:into )?(.+?)\??$", Intent.UPSTREAM_TRACE, None),
        (r"what (?:goes |flows )?into (.+?)\??$", Intent.UPSTREAM_TRACE, None),
        (r"what does (.+?) feed\??$", Intent.DOWNSTREAM_TRACE, None),
        (r"where does (.+?) (?:go|outlet|flow)\??$", Intent.DOWNSTREAM_TRACE, None),
        # === INSTRUMENT QUERIES ===
        (r"(?:what )?(?:are )?(?:the )?instruments (?:on |at |for )?(.+?)\??$", Intent.INSTRUMENTS, None),
        (r"(?:list )?(?:all )?instruments (?:on |at |for )?(.+?)\??$", Intent.INSTRUMENTS, None),
        # === RELATED EQUIPMENT ===
        (r"(?:what(?:'s| is) )?related (?:to |equipment for )?(.+?)\??$", Intent.RELATED_EQUIPMENT, None),
        (r"(?:show )?nearby equipment (?:to |for )?(.+?)\??$", Intent.RELATED_EQUIPMENT, None),
        # === SPECIFIC ATTRIBUTE LOOKUPS (before equipment info) ===
        (r"(?:what(?:'s| is) (?:the )?)?design pressure (?:of |for )?(.+?)\??$", Intent.ATTRIBUTE_LOOKUP, "design_pressure"),
        (r"(?:what(?:'s| is) (?:the )?)?design temperature (?:of |for )?(.+?)\??$", Intent.ATTRIBUTE_LOOKUP, "design_temperature"),
        (r"(?:what(?:'s| is) (?:the )?)?operating pressure (?:of |for )?(.+?)\??$", Intent.ATTRIBUTE_LOOKUP, "operating_pressure"),
        (r"(?:what(?:'s| is) (?:the )?)?operating temperature (?:of |for )?(.+?)\??$", Intent.ATTRIBUTE_LOOKUP, "operating_temperature"),
        (r"(?:what(?:'s| is) (?:the )?)?set pressure (?:of |for )?(.+?)\??$", Intent.ATTRIBUTE_LOOKUP, "set_pressure"),
        # === EQUIPMENT INFO ===
        (r"(?:tell me about |describe )(.+?)\??$", Intent.EQUIPMENT_INFO, None),
        (r"what is ([A-Z]+-?\d+[A-Z]?)\??$", Intent.EQUIPMENT_INFO, None),  # "what is V-730" (tag pattern)
        # === GENERIC ATTRIBUTE LOOKUP (fallback - must be LAST) ===
        (r"(?:what(?:'s| is) (?:the )?)?(.+?) (?:of |for )(.+?)\??$", Intent.ATTRIBUTE_LOOKUP, None),
    ]

    # Path finding patterns (handled separately due to two entities)
    PATH_PATTERNS: list[str] = [
        r"(?:find )?path (?:from )?(.+?) to (.+?)\??$",
        r"how (?:is |are )(.+?) connected to (.+?)\??$",
        r"connection between (.+?) and (.+?)\??$",
        r"trace (?:from )?(.+?) to (.+?)\??$",
    ]

    def __init__(self, known_tags: set[str] | None = None, known_lines: set[str] | None = None):
        self.known_tags = known_tags or set()
        self.known_lines = known_lines or set()

    def parse(self, query: str) -> ParsedQuery:
        """Parse a query into intent and entities."""
        query_lower = query.lower()

        # Check path patterns first (they have two entities)
        for pattern in self.PATH_PATTERNS:
            match = re.search(pattern, query_lower)
            if match and len(match.groups()) >= 2:
                return ParsedQuery(
                    intent=Intent.PATH_FIND,
                    entity_raw=match.group(1).strip(),
                    entity_raw_2=match.group(2).strip(),
                )

        for pattern, intent, attr in self.PATTERNS:
            match = re.search(pattern, query_lower)
            if match:
                groups = match.groups()

                # Compliance patterns have no capture groups
                if len(groups) == 0:
                    return ParsedQuery(
                        intent=intent,
                        entity_raw="",
                    )
                elif intent == Intent.ATTRIBUTE_LOOKUP and attr is None and len(groups) >= 2:
                    return ParsedQuery(
                        intent=intent,
                        attribute=groups[0].strip(),
                        entity_raw=groups[1].strip(),
                    )
                elif len(groups) >= 1:
                    return ParsedQuery(
                        intent=intent,
                        attribute=attr,
                        entity_raw=groups[-1].strip(),
                    )

        # Check for line number mention
        for line_num in self.known_lines:
            if line_num.lower() in query_lower:
                return ParsedQuery(intent=Intent.LINE_INFO, entity_raw=line_num)

        # Default: try to find equipment mention
        for tag in self.known_tags:
            if tag.lower() in query_lower:
                return ParsedQuery(intent=Intent.EQUIPMENT_INFO, entity_raw=tag)

        return ParsedQuery(intent=Intent.UNKNOWN, entity_raw=query)
