import tempfile
from pathlib import Path
import pytest

from memory.database import DatabaseManager
from memory.models import MemoryRecord, TaskItem, UtteranceItem, SearchFilter
from memory.search import MemorySearchEngine

@pytest.fixture
def temp_db():
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tmp:
        db_path = Path(tmp.name)
    db = DatabaseManager(db_path=db_path)
    yield db
    if db_path.exists():
        try:
            db_path.unlink()
        except PermissionError:
            pass

def test_database_crud(temp_db):
    record = MemoryRecord(
        duration=45.5,
        summary="Rover simulation results discussion",
        category="Project",
        importance=9,
        decisions=["Complete simulation by tonight"],
        people=["SPEAKER_00", "SPEAKER_01"],
        deadlines=["Tonight", "10 AM"],
        utterances=[
            UtteranceItem(speaker="SPEAKER_00", start_time=0.0, end_time=4.0, text="Finish the rover report."),
            UtteranceItem(speaker="SPEAKER_01", start_time=4.5, end_time=8.0, text="Simulation results ready tonight.")
        ],
        tasks=[
            TaskItem(task="Send simulation results", person="SPEAKER_01", deadline="10 AM", completed=False)
        ]
    )

    memory_id = temp_db.save_memory(record)
    assert memory_id is not None and memory_id > 0

    retrieved = temp_db.get_memory_by_id(memory_id)
    assert retrieved is not None
    assert retrieved.summary == "Rover simulation results discussion"
    assert retrieved.category == "Project"
    assert retrieved.importance == 9
    assert len(retrieved.utterances) == 2
    assert len(retrieved.tasks) == 1
    assert retrieved.tasks[0].task == "Send simulation results"

    # Toggle task
    task_id = retrieved.tasks[0].id
    assert temp_db.toggle_task_completion(task_id, True) is True
    updated = temp_db.get_memory_by_id(memory_id)
    assert updated.tasks[0].completed is True

    # Delete memory
    assert temp_db.delete_memory(memory_id) is True
    assert temp_db.get_memory_by_id(memory_id) is None

def test_memory_search(temp_db):
    rec1 = MemoryRecord(
        duration=30.0,
        summary="Rover telemetry update",
        category="Project",
        importance=9,
        utterances=[UtteranceItem(speaker="SPEAKER_00", start_time=0.0, end_time=5.0, text="Rover motor test passed.")]
    )
    rec2 = MemoryRecord(
        duration=20.0,
        summary="Buying groceries list",
        category="Personal",
        importance=3,
        utterances=[UtteranceItem(speaker="SPEAKER_01", start_time=0.0, end_time=3.0, text="Buy milk and bread.")]
    )

    temp_db.save_memory(rec1)
    temp_db.save_memory(rec2)

    search_engine = MemorySearchEngine(temp_db)

    # Search by keyword
    results_kw = search_engine.search(SearchFilter(query="rover"))
    assert len(results_kw) == 1
    assert results_kw[0].summary == "Rover telemetry update"

    # Search by category
    results_cat = search_engine.search(SearchFilter(category="Project"))
    assert len(results_cat) == 1

    # Search by importance threshold
    results_imp = search_engine.search(SearchFilter(min_importance=7))
    assert len(results_imp) == 1
    assert results_imp[0].importance == 9
