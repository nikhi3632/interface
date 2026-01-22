#!/usr/bin/env python3
"""
P&ID Query System - Main Entry Point

Usage:
    python -m src.main extract <image_path>    # Extract from P&ID image
    python -m src.main query <question>        # Query extracted data (TODO)
"""

import argparse
import sys

from dotenv import load_dotenv

from src.config import get_config

load_dotenv()


def cmd_extract(args):
    """Run extraction pipeline."""
    from src.perception import PIDExtractor

    config = get_config()
    extractor = PIDExtractor(model=args.model)
    data = extractor.extract(args.image, drawing_id=args.drawing_id)

    # Determine output path
    if args.output:
        output_path = args.output
    else:
        drawing_id = data.get("drawing_id", "sample").replace("/", "-").replace(" ", "_")
        output_path = f"{config.paths.extractions_dir}/{drawing_id}.json"

    extractor.save(data, output_path)

    # Print summary
    print("\n" + "=" * 50)
    print("EXTRACTION SUMMARY")
    print("=" * 50)
    print(f"Drawing:     {data['drawing_id']}")
    print(f"Title:       {data.get('title', 'N/A')}")
    print(f"Equipment:   {len(data['equipment'])} items")
    print(f"Connections: {len(data['connections'])} links")
    print(f"Output:      {output_path}")
    print("=" * 50)

    print("\nEquipment found:")
    for eq in data["equipment"]:
        names = ", ".join(eq.get("names", [])) or "N/A"
        attrs = eq.get("attributes", {})
        attr_str = ", ".join(f"{k}={v}" for k, v in attrs.items()) if attrs else ""
        print(f"  [{eq['type']:15}] {eq['tag']:10} - {names}")
        if attr_str:
            print(f"                           {attr_str}")

    print("\nConnections:")
    for conn in data["connections"]:
        verified = "✓" if conn.get("verified", False) else "?"
        print(f"  {verified} {conn['from']:15} → {conn['to']:15} ({conn['type']}/{conn['relation']})")

    return 0


def cmd_query(args):
    """Query extracted data."""
    from src.knowledge import PIDGraph
    from src.reasoning import QueryExecutor

    config = get_config()
    graph = PIDGraph()
    graph.load_from_dir(config.paths.extractions_dir)
    executor = QueryExecutor(graph)

    if args.interactive:
        # Interactive mode
        print("\nP&ID Query Engine")
        print("=" * 40)
        print("Example queries:")
        print("  - What's the design pressure of V-730?")
        print("  - What feeds into V-730?")
        print("  - Instruments on V-730")
        print("\nType 'quit' to exit.\n")

        while True:
            try:
                query = input("Query> ").strip()
                if query.lower() in ("quit", "exit", "q"):
                    break
                if not query:
                    continue

                result = executor.execute(query)
                _print_result(result)

            except KeyboardInterrupt:
                print("\nGoodbye!")
                break

        return 0

    else:
        # Single query mode
        result = executor.execute(args.question)
        _print_result(result)
        return 0 if result["success"] else 1


def _print_result(result: dict):
    """Print query result."""
    if result["success"]:
        print(f"\n  {result['answer']}")
        if result.get("drawing_id"):
            print(f"  [Source: {result['drawing_id']}]")
    else:
        print(f"\n  Error: {result.get('error', 'Unknown error')}")
        if result.get("suggestions"):
            print(f"  Did you mean: {', '.join(result['suggestions'])}?")
        if result.get("available_attributes"):
            print(f"  Available attributes: {', '.join(result['available_attributes'])}")
    print()


def main():
    config = get_config()

    parser = argparse.ArgumentParser(
        description="P&ID Query System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command", help="Commands")

    # Extract command
    extract_parser = subparsers.add_parser("extract", help="Extract data from P&ID image")
    extract_parser.add_argument("image", help="Path to P&ID image")
    extract_parser.add_argument("-o", "--output", help="Output JSON path")
    extract_parser.add_argument("-d", "--drawing-id", help="Drawing identifier")
    extract_parser.add_argument(
        "-m",
        "--model",
        default=config.model.name,
        help=f"Claude model to use (default: {config.model.name})",
    )

    # Query command
    query_parser = subparsers.add_parser("query", help="Query extracted data")
    query_parser.add_argument("question", nargs="?", default="", help="Question to ask")
    query_parser.add_argument("-d", "--drawing", help="Specific drawing to query")
    query_parser.add_argument("-i", "--interactive", action="store_true", help="Interactive mode")

    args = parser.parse_args()

    if args.command == "extract":
        return cmd_extract(args)
    elif args.command == "query":
        return cmd_query(args)
    else:
        parser.print_help()
        return 1


if __name__ == "__main__":
    sys.exit(main())
