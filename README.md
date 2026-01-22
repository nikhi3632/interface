# P&ID Query System

Extract structured data from P&ID (Piping & Instrumentation Diagram) images and query them using natural language.

**Principle:** *LLM extracts, Graph answers* — VLM extracts structured data once, deterministic graph queries answer questions instantly.

## Architecture

```
┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│  Perception │────▶│  Knowledge  │────▶│  Reasoning  │
│  (VLM)      │     │  (Graph)    │     │  (Queries)  │
└─────────────┘     └─────────────┘     └─────────────┘
     │                    │                    │
 Claude API          O(1) lookups        Intent parsing
 tool_use            Equipment index     22 query types
 Verification        Line index          Safety analysis
                     Control loops       Compliance checks
```

## Installation

```bash
# Clone and setup
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Dev dependencies (ruff, basedpyright, vulture, pytest)
pip install -r requirements-dev.txt

# Set API key
echo "ANTHROPIC_API_KEY=your-key" > .env
```

## Usage

### Extract from P&ID image

```bash
python -m src.perception image.png
```

Outputs JSON to `extractions/` with:
- Equipment (vessels, pumps, instruments, valves)
- Connections (process, instrument, control)
- Lines (size, service, spec)
- Attributes (design pressure, temperature, etc.)

### Query interactively

```bash
python -m src
```

```
query> design pressure of V-730
The design pressure of V-730 is 1440 PSIG

query> what protects V-730 from overpressure?
V-730 is protected by: PSV-730A (set: 52 PSIG)

query> control loops on V-730
Control loops for V-730: level loop (LI-730 → DCS → LCV-730)

query> /help
```

## Query Types

| Category | Examples |
|----------|----------|
| **Attributes** | `design pressure of V-730`, `operating temperature of V-730` |
| **Connections** | `what feeds V-730?`, `where does V-730 go?` |
| **Instruments** | `instruments on V-730` |
| **Control Loops** | `control loops on V-730`, `how is level controlled?` |
| **Lines** | `lines on V-730`, `HC lines`, `VT service lines` |
| **Path Finding** | `path from V-730 to PSV-730A` |
| **Safety** | `what protects V-730 from overpressure?`, `relief path from V-730` |
| **Failure Analysis** | `what happens if LCV-730 fails?` |
| **Compliance** | `do all vessels have relief?`, `unprotected equipment` |
| **Redundancy** | `instruments without redundancy` |
| **Equipment Info** | `describe V-730`, `what is PSV-730A?` |

## CLI Commands

| Command | Description |
|---------|-------------|
| `/help` | Show help |
| `/examples` | Show example queries by category |
| `/equipment` | List all equipment by type |
| `/lines` | List all lines by service |
| `/stats` | Show graph statistics |
| `/quit` | Exit |

## Configuration

Edit `pid_config.toml`:

```toml
[model]
name = "claude-sonnet-4-20250514"

[paths]
extractions_dir = "extractions"

[matching]
tag_threshold = 85  # Fuzzy match threshold

[isa.variables]
L = "level"
P = "pressure"
T = "temperature"
F = "flow"
```

## Project Structure

```
src/
├── __main__.py           # CLI entry point
├── config.py             # Configuration management
├── cli.py                # Interactive REPL
├── perception/
│   ├── __main__.py       # Extractor entry point
│   └── extractor.py      # VLM extraction with tool_use
├── knowledge/
│   ├── schema.py         # Data models
│   └── graph.py          # Knowledge graph
└── reasoning/
    ├── intent.py         # Intent parsing (22 patterns)
    └── executor.py       # Query execution

tests/
├── conftest.py           # Pytest fixtures
├── test_intent.py        # Intent parsing tests
└── test_queries.py       # Query execution tests
```

## Testing

```bash
python -m pytest tests/ -v
```

## Key Features

- **Tool Use Extraction**: Guarantees valid JSON schema from VLM
- **Two-Pass Verification**: Catches missed equipment
- **Fuzzy Tag Matching**: Handles typos and variations
- **Implicit Control Loops**: Detects DCS-based control (LI → LCV)
- **Safety Analysis**: Relief devices, paths, failure impact
- **Compliance Checks**: Relief coverage, instrument redundancy

## License

MIT
