"""Interactive CLI for P&ID Query System."""

import sys
from pathlib import Path

from src.config import get_config
from src.knowledge import PIDGraph
from src.reasoning import QueryExecutor


def print_banner():
    """Print welcome banner."""
    print("\n" + "=" * 60)
    print("  P&ID Query System")
    print("  Type queries in natural language, or /help for commands")
    print("=" * 60 + "\n")


def print_help():
    """Print help message."""
    print("""
Commands:
  /help          Show this help
  /examples      Show example queries
  /equipment     List all equipment tags
  /lines         List all line numbers
  /stats         Show graph statistics
  /quit          Exit the CLI

Example queries:
  design pressure of V-730
  what instruments on V-730?
  relief path from V-730
  do all vessels have relief?
""")


def print_examples():
    """Print example queries by category."""
    print("""
Attribute Queries:
  design pressure of V-730
  operating temperature of V-730
  what is the relief_set of V-730?

Connection Queries:
  what feeds V-730?
  where does V-730 go?
  path from V-730 to PSV-730A

Instrument Queries:
  instruments on V-730
  what control loops for V-730?

Line Queries:
  lines on V-730
  HC lines
  VT service lines

Safety Analysis:
  what protects V-730 from overpressure?
  relief path from V-730
  what happens if LCV-730 fails?

Compliance Checks:
  do all vessels have relief?
  unprotected equipment
  instruments without redundancy

Equipment Info:
  describe V-730
  what is PSV-730A?
  related to V-730
""")


def print_equipment(graph: PIDGraph):
    """Print all equipment tags."""
    by_type: dict[str, list[str]] = {}
    for tag, equip in graph.equipment_index.items():
        by_type.setdefault(equip.type, []).append(tag)

    print("\nEquipment by type:")
    for eq_type, tags in sorted(by_type.items()):
        print(f"  {eq_type}: {', '.join(sorted(tags))}")
    print()


def print_lines(graph: PIDGraph):
    """Print all line numbers."""
    print("\nLines by service:")
    for service, lines in sorted(graph.service_lines.items()):
        line_nums = [ln.line_number for ln in lines]
        print(f"  {service}: {', '.join(line_nums)}")
    print()


def print_stats(graph: PIDGraph):
    """Print graph statistics."""
    print("\nGraph Statistics:")
    print(f"  Drawings: {len(graph.drawings)}")
    print(f"  Equipment: {len(graph.equipment_index)}")
    print(f"  Lines: {len(graph.line_index)}")
    print(f"  Connections: {sum(len(c) for c in graph.outgoing.values())}")
    print()


def format_result(result: dict) -> str:
    """Format query result for display."""
    if not result.get("success"):
        error = result.get("error", "Unknown error")
        suggestions = result.get("suggestions", [])
        msg = f"Error: {error}"
        if suggestions:
            msg += f"\n  Did you mean: {', '.join(suggestions[:5])}"
        return msg

    answer = result.get("answer", "No answer")
    return answer


def run_repl(executor: QueryExecutor, graph: PIDGraph):
    """Run the interactive REPL."""
    print_banner()
    print(f"Loaded {len(graph.equipment_index)} equipment, {len(graph.line_index)} lines")
    print("Type /help for commands\n")

    while True:
        try:
            query = input("query> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not query:
            continue

        # Handle commands
        if query.startswith("/"):
            cmd = query.lower()
            if cmd in ("/quit", "/exit", "/q"):
                print("Goodbye!")
                break
            elif cmd == "/help":
                print_help()
            elif cmd == "/examples":
                print_examples()
            elif cmd == "/equipment":
                print_equipment(graph)
            elif cmd == "/lines":
                print_lines(graph)
            elif cmd == "/stats":
                print_stats(graph)
            else:
                print(f"Unknown command: {query}")
                print("Type /help for available commands")
            continue

        # Execute query
        result = executor.execute(query)
        print()
        print(format_result(result))
        print()


def main():
    """Main entry point."""
    config = get_config()
    extractions_dir = config.paths.extractions_dir

    # Check for extractions
    path = Path(extractions_dir)
    if not path.exists() or not list(path.glob("*.json")):
        print(f"Error: No extractions found in {extractions_dir}")
        print("Run the extractor first: python -m src.perception.extractor <image>")
        sys.exit(1)

    # Load graph
    graph = PIDGraph()
    graph.load_from_dir(extractions_dir)

    if not graph.equipment_index:
        print("Error: No equipment found in extractions")
        sys.exit(1)

    # Create executor and run REPL
    executor = QueryExecutor(graph)
    run_repl(executor, graph)


if __name__ == "__main__":
    main()
