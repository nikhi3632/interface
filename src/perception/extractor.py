"""
P&ID Extraction Pipeline

Extracts structured data from P&ID images using Vision LLM.
- Tool use for reliable structured output
- Multi-pass verification
- Confidence scoring
"""

import base64
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import anthropic
from anthropic.types import ToolUseBlock

from src.config import get_config

ImageMediaType = Literal["image/png", "image/jpeg", "image/gif", "image/webp"]

# Tool definitions for structured extraction
EXTRACTION_TOOL = {
    "name": "record_extraction",
    "description": "Record the extracted P&ID data in structured format",
    "input_schema": {
        "type": "object",
        "properties": {
            "title_block": {
                "type": "object",
                "properties": {
                    "drawing_number": {"type": "string"},
                    "title": {"type": "string"},
                    "revision": {"type": "string"},
                    "company": {"type": "string"},
                },
                "required": ["drawing_number", "title"],
            },
            "equipment": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "tag": {"type": "string", "description": "Equipment tag (e.g., V-730, PI-730A)"},
                        "type": {
                            "type": "string",
                            "enum": ["vessel", "pump", "exchanger", "valve", "instrument", "tank", "compressor"],
                        },
                        "names": {"type": "array", "items": {"type": "string"}},
                        "attributes": {
                            "type": "object",
                            "additionalProperties": {"type": "string"},
                        },
                        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                    },
                    "required": ["tag", "type", "confidence"],
                },
            },
            "lines": {
                "type": "array",
                "description": "Process lines/pipes with their specifications",
                "items": {
                    "type": "object",
                    "properties": {
                        "line_number": {
                            "type": "string",
                            "description": 'Full line number (e.g., 4"-HC-101, 2"-CW-205)',
                        },
                        "size": {"type": "string", "description": 'Pipe size (e.g., 4", 2", 6")'},
                        "service": {
                            "type": "string",
                            "description": "Service code (e.g., HC=hydrocarbon, CW=cooling water, ST=steam)",
                        },
                        "spec": {"type": "string", "description": "Pipe specification/class (e.g., A1, B2)"},
                        "insulation": {
                            "type": "string",
                            "description": "Insulation code (e.g., H=hot, C=cold, P=personnel)",
                        },
                        "from_equipment": {"type": "string", "description": "Source equipment tag"},
                        "to_equipment": {"type": "string", "description": "Destination equipment tag"},
                        "from_drawing": {"type": "string", "description": "Reference to source drawing"},
                        "to_drawing": {"type": "string", "description": "Reference to destination drawing"},
                        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                    },
                    "required": ["line_number", "confidence"],
                },
            },
            "connections": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "from": {"type": "string", "description": "Source equipment tag"},
                        "to": {"type": "string", "description": "Destination equipment tag"},
                        "type": {"type": "string", "enum": ["process", "instrument", "electrical", "pneumatic"]},
                        "relation": {
                            "type": "string",
                            "enum": ["inlet", "outlet", "relief", "measurement", "control", "signal"],
                        },
                        "line_number": {"type": "string", "description": "Line number for process connections"},
                        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                    },
                    "required": ["from", "to", "type", "confidence"],
                },
            },
        },
        "required": ["title_block", "equipment", "connections"],
    },
}

VERIFICATION_TOOL = {
    "name": "record_verification",
    "description": "Record verification results for extracted P&ID data",
    "input_schema": {
        "type": "object",
        "properties": {
            "verified_tags": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Tags that were correctly extracted",
            },
            "missing_equipment": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "tag": {"type": "string"},
                        "type": {"type": "string"},
                        "reason": {"type": "string"},
                    },
                    "required": ["tag", "type"],
                },
            },
            "corrections": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Any corrections needed to extracted tags",
            },
        },
        "required": ["verified_tags", "missing_equipment"],
    },
}


class PIDExtractor:
    """Extracts structured data from P&ID images using tool use."""

    def __init__(self, model: str | None = None):
        self.config = get_config()
        self.client = anthropic.Anthropic()
        self.model = model or self.config.model.name

    def _build_isa_reference(self) -> str:
        """Build ISA reference dynamically from configuration."""
        isa = self.config.isa

        # Build variable letters section
        var_lines = ", ".join(f"{k}={v.title()}" for k, v in sorted(isa.variables.items()))

        # Build function letters section
        func_lines = ", ".join(f"{k}={v.title()}" for k, v in sorted(isa.functions.items()))

        # Build equipment prefixes section
        equip_lines = ", ".join(f"{k}-###={v.title()}" for k, v in sorted(isa.equipment_prefixes.items()))

        return f"""## P&ID Tag Convention (ISA-5.1)

First letter = Measured Variable:
  {var_lines}

Function letters:
  {func_lines}

Examples:
  LI-### = Level Indicator, PI-### = Pressure Indicator
  LC-### = Level Controller, LCV-### = Level Control Valve
  PSV-### = Pressure Safety Valve, LSH-### = Level Switch High

Equipment prefixes: {equip_lines}"""

    def _load_image(self, image_path: str) -> tuple[str, ImageMediaType]:
        """Load image as base64."""
        path = Path(image_path)
        media_types: dict[str, ImageMediaType] = {
            ".png": "image/png",
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".gif": "image/gif",
            ".webp": "image/webp",
        }
        media_type = media_types.get(path.suffix.lower(), "image/png")

        with open(path, "rb") as f:
            data = base64.standard_b64encode(f.read()).decode("utf-8")
        return data, media_type

    def _call_with_tool(
        self,
        image_path: str,
        prompt: str,
        tool: dict[str, Any],
        max_tokens: int = 4096,
    ) -> dict[str, Any]:
        """Call VLM with a tool and return structured output."""
        image_data, media_type = self._load_image(image_path)

        message = self.client.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            tools=[tool],  # type: ignore[list-item]
            tool_choice={"type": "tool", "name": tool["name"]},
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "source": {"type": "base64", "media_type": media_type, "data": image_data}},
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
        )

        # Extract tool use result
        for block in message.content:
            if isinstance(block, ToolUseBlock) and block.name == tool["name"]:
                return block.input  # type: ignore[return-value]

        raise ValueError(f"No tool use found in response: {message.content}")

    def extract(self, image_path: str, drawing_id: str | None = None, verify: bool = True) -> dict[str, Any]:
        """Extract structured data from P&ID."""
        print(f"Extracting: {image_path}")

        # Main extraction with tool use
        print("  Pass 1: Extracting equipment, lines, and connections...")
        data = self._extract_main(image_path)

        equipment = data.get("equipment", [])
        lines = data.get("lines", [])
        connections = data.get("connections", [])
        print(f"    Found {len(equipment)} equipment, {len(lines)} lines, {len(connections)} connections")

        # Verification pass
        if verify and equipment:
            print("  Pass 2: Verifying...")
            verified = self._verify(image_path, equipment)
            data = self._merge_verification(data, verified)
            print(f"    Added {len(data.get('equipment', [])) - len(equipment)} equipment")

        # Build result
        title_block = data.get("title_block", {})
        result: dict[str, Any] = {
            "drawing_id": drawing_id or title_block.get("drawing_number", "UNKNOWN"),
            "revision": title_block.get("revision", ""),
            "title": title_block.get("title", ""),
            "extracted_at": datetime.now().isoformat(),
            "image_path": str(image_path),
            "equipment": data.get("equipment", []),
            "connections": data.get("connections", []),
        }

        # Include lines if any were extracted
        if data.get("lines"):
            result["lines"] = data["lines"]

        # Calculate confidence
        confidences = [e.get("confidence", 0.8) for e in result["equipment"]]
        confidences += [c.get("confidence", 0.8) for c in result["connections"]]
        confidences += [ln.get("confidence", 0.8) for ln in result.get("lines", [])]
        result["avg_confidence"] = sum(confidences) / len(confidences) if confidences else 0

        print(f"  Done. Confidence: {result['avg_confidence']:.0%}")
        return result

    def _extract_main(self, image_path: str) -> dict[str, Any]:
        """Main extraction pass using tool use."""
        isa_ref = self._build_isa_reference()

        prompt = f"""{isa_ref}

Analyze this P&ID diagram and extract ALL equipment, lines, and connections.

CRITICAL: Extract COMPLETE tag numbers with full suffixes. For example:
- "V-101" not just "V"
- "PI-101A" not just "PI"
- "LCV-101" not just "LCV"
- "PSV-101A" and "PSV-101B" separately, not just "PSV-101"

## Extract the following:

### 1. Title Block
Drawing number, title, revision (usually in bottom-right corner)

### 2. Major Equipment
Vessels (V-###), pumps (P-###), exchangers (E-###), tanks (T-###)
- Extract attributes from equipment databoxes with SEPARATE fields:
  - design_pressure: Pressure value only (e.g., "1440 PSIG" NOT "1440 PSIG @ 100°F")
  - design_temperature: Temperature value only (e.g., "100°F")
  - operating_pressure: Operating pressure value only (e.g., "250 PSIG")
  - operating_temperature: Operating temperature value only
  - relief_set: Relief valve set pressure (e.g., "52 PSIG")
  - IMPORTANT: Split "pressure @ temperature" into separate fields

### 3. Instruments
Circles/bubbles with ISA tags:
- Level: LI, LT, LC, LG, LSH, LSL
- Pressure: PI, PT, PC, PSV, PSH, PSL
- Temperature: TI, TT, TC, TSH, TSL
- Flow: FI, FT, FC, FCV
- Other: PDI, AI, hand valves
- Note A/B/C suffixes for redundant instruments

### 4. Valves
Control valves (xCV), safety valves (PSV), hand valves (HV)
- Extract set_pressure for safety valves

### 5. Process Lines (IMPORTANT)
Extract ALL line numbers visible on the drawing. Line numbers typically appear as labels on pipes.
Format is usually: SIZE"-SERVICE-NUMBER (e.g., 4"-HC-101, 2"-CW-205)
- **size**: Pipe diameter (e.g., 4", 2", 6")
- **service**: Service code indicating fluid type:
  - HC = Hydrocarbon, CW = Cooling Water, ST = Steam
  - BFW = Boiler Feed Water, IA = Instrument Air, N2 = Nitrogen
  - FG = Fuel Gas, FL = Flare, DR = Drain, VT = Vent
- **spec**: Pipe specification class if shown (e.g., A1, B2, C3)
- **insulation**: Insulation code if shown (H=hot, C=cold, P=personnel protection)
- **from_equipment/to_equipment**: Equipment tags the line connects
- **from_drawing/to_drawing**: "From/To Drawing X" references for lines continuing off-sheet

### 6. Connections
Process piping and instrument signal lines between equipment.
- For process connections, include the line_number if visible.

Extract EVERY tagged item and line number visible. Use the tool to record findings."""

        return self._call_with_tool(
            image_path,
            prompt,
            EXTRACTION_TOOL,
            max_tokens=self.config.model.max_tokens_extract,
        )

    def _verify(self, image_path: str, equipment: list[dict[str, Any]]) -> dict[str, Any]:
        """Verification pass using tool use."""
        tags = [e["tag"] for e in equipment]

        # Group by type prefix for completeness check
        prefixes = set()
        for tag in tags:
            parts = tag.split("-")
            if parts:
                prefixes.add(parts[0])

        prompt = f"""Verify this P&ID extraction by carefully re-examining the diagram.

Equipment tags found: {json.dumps(tags)}
Instrument types found: {sorted(prefixes)}

VERIFICATION CHECKLIST - Look for ANY missing:
1. Level instruments: LI, LT, LC, LG, LSH, LSL (level indicator/transmitter/controller/gauge/switches)
2. Pressure instruments: PI, PT, PSV, PSH, PSL (pressure indicator/transmitter/safety valve/switches)
3. Temperature instruments: TI, TT, TC, TSH, TSL (temperature indicator/transmitter/controller/switches)
4. Flow instruments: FI, FT, FC, FCV (flow indicator/transmitter/controller/valve)
5. Other: PDI, AI, hand valves, control valves

For EACH category above, scan the drawing and confirm if any instruments of that type are missing.

Use the tool to record verified tags and any missing equipment."""

        return self._call_with_tool(
            image_path,
            prompt,
            VERIFICATION_TOOL,
            max_tokens=self.config.model.max_tokens_verify,
        )

    def _merge_verification(self, data: dict[str, Any], verified: dict[str, Any]) -> dict[str, Any]:
        """Merge verification results."""
        verified_tags = set(t.upper() for t in verified.get("verified_tags", []))

        for equip in data.get("equipment", []):
            equip["verified"] = equip["tag"].upper() in verified_tags

        for missing in verified.get("missing_equipment", []):
            if missing.get("tag"):
                data.setdefault("equipment", []).append(
                    {
                        "tag": missing["tag"],
                        "type": missing.get("type", "instrument"),
                        "names": [],
                        "attributes": {},
                        "confidence": 0.7,
                        "added_in_verification": True,
                    }
                )

        return data

    def save(self, data: dict[str, Any], output_path: str) -> None:
        """Save extraction to JSON."""
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
        print(f"Saved: {output_path}")

    def extract_batch(
        self,
        input_dir: str,
        output_dir: str | None = None,
        pattern: str = "*.png",
        verify: bool = True,
    ) -> list[dict[str, Any]]:
        """Extract from multiple P&ID images in a directory.

        Args:
            input_dir: Directory containing P&ID images
            output_dir: Directory for output JSON files (defaults to config.paths.extractions_dir)
            pattern: Glob pattern for image files (default: *.png)
            verify: Whether to run verification pass

        Returns:
            List of extraction results
        """
        input_path = Path(input_dir)
        output_path = Path(output_dir or self.config.paths.extractions_dir)

        if not input_path.exists():
            raise FileNotFoundError(f"Input directory not found: {input_dir}")

        # Find all matching images
        image_files = list(input_path.glob(pattern))
        # Also check for other image formats
        for ext in ["*.jpg", "*.jpeg", "*.gif", "*.webp"]:
            if ext != pattern:
                image_files.extend(input_path.glob(ext))

        if not image_files:
            print(f"No images found in {input_dir} matching {pattern}")
            return []

        print(f"Found {len(image_files)} images to process")
        results = []

        for i, image_file in enumerate(sorted(image_files), 1):
            print(f"\n[{i}/{len(image_files)}] Processing: {image_file.name}")
            try:
                data = self.extract(str(image_file), verify=verify)
                results.append(data)

                # Generate output filename from drawing_id
                drawing_id = str(data["drawing_id"]).replace("/", "-").replace(" ", "_")
                output_file = output_path / f"{drawing_id}.json"
                self.save(data, str(output_file))

            except Exception as e:
                print(f"  ERROR: {e}")
                results.append({"error": str(e), "image_path": str(image_file)})

        print(f"\nBatch complete: {len([r for r in results if 'error' not in r])}/{len(results)} successful")
        return results


def main() -> None:
    """CLI entry point."""
    import argparse

    from dotenv import load_dotenv

    load_dotenv()

    config = get_config()

    parser = argparse.ArgumentParser(description="Extract structured data from P&ID images")
    parser.add_argument("input", help="Image file or directory for batch processing")
    parser.add_argument("-o", "--output", help="Output directory (default: from config)")
    parser.add_argument("-b", "--batch", action="store_true", help="Batch process directory")
    parser.add_argument("--pattern", default="*.png", help="File pattern for batch mode (default: *.png)")
    parser.add_argument("--no-verify", action="store_true", help="Skip verification pass")
    parser.add_argument("--model", help="Override model name")

    args = parser.parse_args()

    extractor = PIDExtractor(model=args.model)
    output_dir = args.output or config.paths.extractions_dir

    if args.batch or Path(args.input).is_dir():
        # Batch processing
        results = extractor.extract_batch(
            args.input,
            output_dir=output_dir,
            pattern=args.pattern,
            verify=not args.no_verify,
        )
        total = len(results)
        success = len([r for r in results if "error" not in r])
        print(f"\nBatch summary: {success}/{total} successful extractions")
    else:
        # Single file processing
        data = extractor.extract(args.input, verify=not args.no_verify)
        drawing_id = str(data["drawing_id"]).replace("/", "-").replace(" ", "_")
        extractor.save(data, f"{output_dir}/{drawing_id}.json")
        print(f"\nExtracted {len(data['equipment'])} equipment, {len(data['connections'])} connections")


# Run via: python -m src.perception
