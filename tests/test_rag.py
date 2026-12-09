from pathlib import Path

from traffic_vision.rag import DocumentSearch


def test_source_citation_and_abstention():
    search = DocumentSearch(Path(__file__).resolve().parents[1] / "corpus" / "traffic_sources.json")
    response = search.answer("What does roadway occupancy mean?")
    assert not response["abstained"]
    assert "http" in response["answer"]
    assert search.answer("Why did this specific jam happen?")["abstained"]
