"""Pytest fixtures for P&ID Query System tests."""

import json
from pathlib import Path

import pytest

from src.knowledge import PIDGraph
from src.knowledge.schema import Drawing
from src.reasoning import QueryExecutor


@pytest.fixture
def extraction_path() -> Path:
    """Path to test extraction file."""
    extractions_dir = Path(__file__).parent.parent / "extractions"
    # Find any extraction file
    json_files = list(extractions_dir.glob("*.json"))
    if not json_files:
        raise FileNotFoundError(f"No extraction files found in {extractions_dir}")
    return json_files[0]


@pytest.fixture
def extraction_data(extraction_path: Path) -> dict:
    """Load extraction data."""
    with open(extraction_path) as f:
        return json.load(f)


@pytest.fixture
def graph(extraction_data: dict) -> PIDGraph:
    """Create a PIDGraph from extraction data."""
    g = PIDGraph()
    drawing = Drawing.from_dict(extraction_data)
    g.add_drawing(drawing)
    return g


@pytest.fixture
def executor(graph: PIDGraph) -> QueryExecutor:
    """Create a QueryExecutor with the test graph."""
    return QueryExecutor(graph)
