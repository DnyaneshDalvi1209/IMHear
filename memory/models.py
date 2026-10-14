from datetime import datetime
from typing import Optional
from pydantic import BaseModel, Field

class TaskItem(BaseModel):
    id: Optional[int] = None
    memory_id: Optional[int] = None
    task: str
    person: Optional[str] = None
    deadline: Optional[str] = None
    completed: bool = False

class UtteranceItem(BaseModel):
    id: Optional[int] = None
    memory_id: Optional[int] = None
    speaker: str
    start_time: float
    end_time: float
    text: str

class MemoryRecord(BaseModel):
    id: Optional[int] = None
    timestamp: str = Field(default_factory=lambda: datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    duration: float
    summary: str
    category: str
    importance: int = Field(ge=1, le=10)
    audio_path: Optional[str] = None
    transcript_path: Optional[str] = None
    decisions: list[str] = Field(default_factory=list)
    people: list[str] = Field(default_factory=list)
    deadlines: list[str] = Field(default_factory=list)
    created_at: str = Field(default_factory=lambda: datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    
    utterances: list[UtteranceItem] = Field(default_factory=list)
    tasks: list[TaskItem] = Field(default_factory=list)

class SearchFilter(BaseModel):
    query: Optional[str] = None
    category: Optional[str] = None
    min_importance: Optional[int] = None
    max_importance: Optional[int] = None
    start_date: Optional[str] = None
    end_date: Optional[str] = None
