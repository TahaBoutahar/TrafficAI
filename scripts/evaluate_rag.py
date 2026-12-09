"""Evaluate prewritten questions against source retrieval and abstention."""

import json
from pathlib import Path

from traffic_vision.rag import DocumentSearch


root = Path(__file__).resolve().parents[1]
search = DocumentSearch(root / "corpus" / "traffic_sources.json")
questions = json.loads((root / "corpus" / "evaluation_questions.json").read_text())
correct = 0
abstentions = 0
for item in questions:
    response = search.answer(item["question"])
    retrieved = search.search(item["question"])
    if item.get("abstain"):
        success = response["abstained"]
        abstentions += int(success)
    else:
        success = item["source"] in [source["id"] for source in retrieved]
        correct += int(success)
    print(("PASS" if success else "FAIL"), item["question"])
print(f"Recall@3: {correct}/{sum('source' in q for q in questions)}")
print(f"Abstentions: {abstentions}/{sum(q.get('abstain', False) for q in questions)}")
