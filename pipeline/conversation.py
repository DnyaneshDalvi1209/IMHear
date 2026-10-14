import logging
import time
from pathlib import Path
from typing import Any

from audio.preprocessing import preprocess_audio, get_audio_duration
from stt.whisper_engine import WhisperSTTEngine
from diarization.pyannote_engine import PyannoteDiarizationEngine
from pipeline.align import align_transcript_and_diarization, AlignedUtterance
from llm.gemma import GemmaAnalyzer
from memory.database import DatabaseManager
from memory.models import MemoryRecord, UtteranceItem, TaskItem
from utils.benchmark import BenchmarkTracker

logger = logging.getLogger(__name__)

class ConversationPipeline:
    """
    Master pipeline orchestrating audio processing, STT, diarization, alignment, LLM memory extraction, and DB storage.
    """
    def __init__(
        self,
        stt_engine: WhisperSTTEngine = None,
        diarization_engine: PyannoteDiarizationEngine = None,
        llm_analyzer: GemmaAnalyzer = None,
        db_manager: DatabaseManager = None
    ):
        self.stt_engine = stt_engine or WhisperSTTEngine()
        self.diarization_engine = diarization_engine or PyannoteDiarizationEngine()
        self.llm_analyzer = llm_analyzer or GemmaAnalyzer()
        self.db_manager = db_manager or DatabaseManager()

    def process_conversation(
        self,
        audio_path: str | Path,
        save_to_db: bool = True
    ) -> dict[str, Any]:
        """
        Executes complete end-to-end conversation memory processing pipeline.
        
        Args:
            audio_path: Path to raw input audio file.
            save_to_db: Whether to persist memory into SQLite database.
            
        Returns:
            Dictionary containing aligned utterances, extracted structured memory, benchmark metrics, and DB record ID.
        """
        audio_path = Path(audio_path)
        tracker = BenchmarkTracker()
        tracker.start_total()

        # Step 1: Audio Preprocessing
        logger.info("=== STEP 1: Audio Preprocessing ===")
        step1_start = time.time()
        processed_audio = preprocess_audio(audio_path)
        audio_duration = get_audio_duration(processed_audio)
        tracker.record_step("preprocessing", time.time() - step1_start)

        # Step 2: Speech-to-Text Transcription
        logger.info("=== STEP 2: Speech-to-Text (Faster-Whisper) ===")
        stt_result = self.stt_engine.transcribe(processed_audio)
        tracker.record_step("stt", stt_result.inference_time_seconds)

        # Step 3: Speaker Diarization
        logger.info("=== STEP 3: Speaker Diarization (Pyannote) ===")
        diarization_failed = False
        try:
            diar_result = self.diarization_engine.diarize(processed_audio)
            speaker_segments = diar_result.segments
            tracker.record_step("diarization", diar_result.inference_time_seconds)
        except Exception as e:
            logger.warning(f"Speaker diarization failed or was skipped: {e}. Falling back to default speaker.")
            speaker_segments = []
            diarization_failed = True
            tracker.record_step("diarization", 0.0)

        # Step 4: Timestamp Overlap Alignment
        logger.info("=== STEP 4: Speaker/Transcript Alignment ===")
        step4_start = time.time()
        aligned_utterances = align_transcript_and_diarization(
            stt_result.segments,
            speaker_segments
        )
        tracker.record_step("alignment", time.time() - step4_start)

        # Build formatted transcript for LLM
        formatted_transcript_lines = [u.to_formatted_line() for u in aligned_utterances]
        formatted_transcript_text = "\n".join(formatted_transcript_lines)

        # Clear GPU VRAM cache and collect garbage before invoking local LLM
        import gc
        import torch
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Step 5: LLM Conversation Analysis
        logger.info("=== STEP 5: Conversation Understanding (Gemma via Ollama) ===")
        llm_memory = self.llm_analyzer.analyze_transcript(formatted_transcript_text)
        tracker.record_step("llm_analysis", llm_memory.get("inference_time_seconds", 0.0))

        tracker.end_total()
        metrics = tracker.get_summary(audio_duration)

        # Build MemoryRecord object
        utterance_items = [
            UtteranceItem(
                speaker=u.speaker,
                start_time=u.start_time,
                end_time=u.end_time,
                text=u.text
            )
            for u in aligned_utterances
        ]

        task_items = [
            TaskItem(
                task=t["task"],
                person=t.get("person"),
                deadline=t.get("deadline"),
                completed=t.get("completed", False)
            )
            for t in llm_memory.get("tasks", [])
        ]

        memory_record = MemoryRecord(
            duration=round(audio_duration, 2),
            summary=llm_memory.get("summary", "Conversation transcript processed."),
            category=llm_memory.get("category", "General"),
            importance=llm_memory.get("importance", 5),
            audio_path=str(audio_path),
            transcript_path=str(processed_audio.with_suffix(".txt")),
            decisions=llm_memory.get("decisions", []),
            people=llm_memory.get("people", []),
            deadlines=llm_memory.get("deadlines", []),
            utterances=utterance_items,
            tasks=task_items
        )

        memory_id = None
        if save_to_db:
            logger.info("=== STEP 6: Saving Memory to SQLite Database ===")
            memory_id = self.db_manager.save_memory(memory_record)
            memory_record.id = memory_id

        return {
            "memory_id": memory_id,
            "memory_record": memory_record,
            "aligned_utterances": aligned_utterances,
            "formatted_transcript": formatted_transcript_text,
            "detected_language": stt_result.language,
            "diarization_failed": diarization_failed,
            "metrics": metrics
        }
