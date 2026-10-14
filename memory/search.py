import logging
import sqlite3
from typing import Optional

from memory.database import DatabaseManager
from memory.models import MemoryRecord, SearchFilter

logger = logging.getLogger(__name__)

class MemorySearchEngine:
    """
    Parametric search and filtering engine for stored memories.
    """
    def __init__(self, db_manager: DatabaseManager):
        self.db = db_manager

    def search(self, filters: SearchFilter) -> list[MemoryRecord]:
        """
        Executes multi-criteria search based on SearchFilter.
        """
        query_parts = ["SELECT DISTINCT m.id FROM memories m LEFT JOIN utterances u ON m.id = u.memory_id LEFT JOIN tasks t ON m.id = t.memory_id WHERE 1=1"]
        params = []

        if filters.category and filters.category != "All":
            query_parts.append("AND m.category = ?")
            params.append(filters.category)

        if filters.min_importance is not None:
            query_parts.append("AND m.importance >= ?")
            params.append(filters.min_importance)

        if filters.max_importance is not None:
            query_parts.append("AND m.importance <= ?")
            params.append(filters.max_importance)

        if filters.start_date:
            query_parts.append("AND m.timestamp >= ?")
            params.append(filters.start_date)

        if filters.end_date:
            query_parts.append("AND m.timestamp <= ?")
            params.append(filters.end_date)

        if filters.query and filters.query.strip():
            kw = f"%{filters.query.strip()}%"
            query_parts.append(
                "AND (m.summary LIKE ? OR m.decisions_json LIKE ? OR m.people_json LIKE ? OR u.text LIKE ? OR t.task LIKE ?)"
            )
            params.extend([kw, kw, kw, kw, kw])

        query_parts.append("ORDER BY m.id DESC")
        full_sql = " ".join(query_parts)

        logger.info(f"Executing search query with params: {params}")

        matching_ids = []
        with self.db.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(full_sql, params)
            rows = cursor.fetchall()
            matching_ids = [r["id"] for r in rows]

        results = []
        for mid in matching_ids:
            record = self.db.get_memory_by_id(mid)
            if record:
                results.append(record)

        return results
