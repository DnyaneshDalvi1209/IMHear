import pytest
from llm.gemma import GemmaAnalyzer

def test_clean_and_parse_json_valid():
    analyzer = GemmaAnalyzer()
    raw_json = """
    ```json
    {
        "summary": "Rover project completion plan.",
        "category": "Project",
        "importance": 9,
        "tasks": [
            {"task": "Complete simulation results", "person": "SPEAKER_01", "deadline": "Tonight", "completed": false}
        ],
        "decisions": ["Finish rover report tomorrow"],
        "people": ["SPEAKER_00", "SPEAKER_01"],
        "deadlines": ["Tonight", "10 AM"]
    }
    ```
    """

    parsed = analyzer._clean_and_parse_json(raw_json)

    assert parsed["parse_success"] is True
    assert parsed["summary"] == "Rover project completion plan."
    assert parsed["category"] == "Project"
    assert parsed["importance"] == 9
    assert len(parsed["tasks"]) == 1
    assert parsed["tasks"][0]["task"] == "Complete simulation results"
    assert parsed["tasks"][0]["person"] == "SPEAKER_01"

def test_clean_and_parse_json_invalid_category_clamped():
    analyzer = GemmaAnalyzer()
    raw_json = """
    {
        "summary": "Random discussion.",
        "category": "NonExistentCategory",
        "importance": 15
    }
    """

    parsed = analyzer._clean_and_parse_json(raw_json)

    assert parsed["category"] == "General"  # Fallback to General
    assert parsed["importance"] == 10  # Clamped to max 10

def test_fallback_on_total_garbage():
    analyzer = GemmaAnalyzer()
    garbage = "I am an AI assistant and I don't feel like returning JSON."
    parsed = analyzer._clean_and_parse_json(garbage)

    assert parsed["parse_success"] is False
    assert "General" in parsed["category"]
