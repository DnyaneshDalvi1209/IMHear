import json
import logging
import sqlite3
from pathlib import Path
from typing import Optional

import config
from memory.models import MemoryRecord, TaskItem, UtteranceItem

logger = logging.getLogger(__name__)

class DatabaseManager:
    """
    Manages local SQLite database storage for IMHear structured memories.
    """
    def __init__(self, db_path: str | Path = None):
        self.db_path = Path(db_path or config.DATABASE_PATH)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_db()

    def get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def init_db(self):
        """
        Creates SQLite tables for memories, utterances, and tasks if they do not exist.
        """
        logger.info(f"Initializing SQLite database at: {self.db_path}")
        with self.get_connection() as conn:
            cursor = conn.cursor()
            
            # Table 1: memories
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    duration REAL NOT NULL,
                    summary TEXT NOT NULL,
                    category TEXT NOT NULL,
                    importance INTEGER NOT NULL,
                    audio_path TEXT,
                    transcript_path TEXT,
                    decisions_json TEXT,
                    people_json TEXT,
                    deadlines_json TEXT,
                    created_at TEXT NOT NULL
                )
            """)

            # Table 2: utterances
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS utterances (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    memory_id INTEGER NOT NULL,
                    speaker TEXT NOT NULL,
                    start_time REAL NOT NULL,
                    end_time REAL NOT NULL,
                    text TEXT NOT NULL,
                    FOREIGN KEY (memory_id) REFERENCES memories(id) ON DELETE CASCADE
                )
            """)

            # Table 3: tasks
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS tasks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    memory_id INTEGER NOT NULL,
                    task TEXT NOT NULL,
                    person TEXT,
                    deadline TEXT,
                    completed INTEGER NOT NULL DEFAULT 0,
                    FOREIGN KEY (memory_id) REFERENCES memories(id) ON DELETE CASCADE
                )
            """)
            
            conn.commit()

    def save_memory(self, record: MemoryRecord) -> int:
        """
        Inserts a MemoryRecord with nested utterances and tasks atomically.
        Returns newly inserted memory_id.
        """
        with self.get_connection() as conn:
            cursor = conn.cursor()
            
            cursor.execute("""
                INSERT INTO memories (
                    timestamp, duration, summary, category, importance,
                    audio_path, transcript_path, decisions_json, people_json,
                    deadlines_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                record.timestamp,
                record.duration,
                record.summary,
                record.category,
                record.importance,
                record.audio_path,
                record.transcript_path,
                json.dumps(record.decisions),
                json.dumps(record.people),
                json.dumps(record.deadlines),
                record.created_at
            ))
            
            memory_id = cursor.lastrowid
            
            # Insert utterances
            for u in record.utterances:
                cursor.execute("""
                    INSERT INTO utterances (memory_id, speaker, start_time, end_time, text)
                    VALUES (?, ?, ?, ?, ?)
                """, (memory_id, u.speaker, u.start_time, u.end_time, u.text))

            # Insert tasks
            for t in record.tasks:
                cursor.execute("""
                    INSERT INTO tasks (memory_id, task, person, deadline, completed)
                    VALUES (?, ?, ?, ?, ?)
                """, (memory_id, t.task, t.person, t.deadline, 1 if t.completed else 0))

            conn.commit()
            logger.info(f"Successfully saved Memory #{memory_id} to database.")
            return memory_id

    def get_memory_by_id(self, memory_id: int) -> Optional[MemoryRecord]:
        """
        Retrieves a full MemoryRecord including nested utterances and tasks.
        """
        with self.get_connection() as conn:
            cursor = conn.cursor()
            
            cursor.execute("SELECT * FROM memories WHERE id = ?", (memory_id,))
            row = cursor.fetchone()
            if not row:
                return None

            # Fetch utterances
            cursor.execute("SELECT * FROM utterances WHERE memory_id = ? ORDER BY start_time ASC", (memory_id,))
            utt_rows = cursor.fetchall()
            utterances = [
                UtteranceItem(
                    id=r["id"],
                    memory_id=r["memory_id"],
                    speaker=r["speaker"],
                    start_time=r["start_time"],
                    end_time=r["end_time"],
                    text=r["text"]
                ) for r in utt_rows
            ]

            # Fetch tasks
            cursor.execute("SELECT * FROM tasks WHERE memory_id = ?", (memory_id,))
            task_rows = cursor.fetchall()
            tasks = [
                TaskItem(
                    id=r["id"],
                    memory_id=r["memory_id"],
                    task=r["task"],
                    person=r["person"],
                    deadline=r["deadline"],
                    completed=bool(r["completed"])
                ) for r in task_rows
            ]

            return MemoryRecord(
                id=row["id"],
                timestamp=row["timestamp"],
                duration=row["duration"],
                summary=row["summary"],
                category=row["category"],
                importance=row["importance"],
                audio_path=row["audio_path"],
                transcript_path=row["transcript_path"],
                decisions=json.loads(row["decisions_json"] or "[]"),
                people=json.loads(row["people_json"] or "[]"),
                deadlines=json.loads(row["deadlines_json"] or "[]"),
                created_at=row["created_at"],
                utterances=utterances,
                tasks=tasks
            )

    def get_all_memories(self, limit: int = 50) -> list[MemoryRecord]:
        """
        Returns recent memories ordered by ID descending.
        """
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT id FROM memories ORDER BY id DESC LIMIT ?", (limit,))
            rows = cursor.fetchall()
            
        memories = []
        for r in rows:
            mem = self.get_memory_by_id(r["id"])
            if mem:
                memories.append(mem)
        return memories

    def delete_memory(self, memory_id: int) -> bool:
        """
        Deletes a memory record and cascade deletes associated tasks & utterances.
        """
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
            conn.commit()
            return cursor.rowcount > 0

    def toggle_task_completion(self, task_id: int, completed: bool) -> bool:
        """
        Updates task completion state.
        """
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("UPDATE tasks SET completed = ? WHERE id = ?", (1 if completed else 0, task_id))
            conn.commit()
            return cursor.rowcount > 0
