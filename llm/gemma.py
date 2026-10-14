import json
import logging
import re
import time
from typing import Any
import ollama

import config

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are IMHear, a privacy-first wearable cognitive memory assistant.
Your task is to convert a speaker-labelled conversation transcript into structured memory.

You MUST respond ONLY with a single valid JSON object. Do not include introductory text, explanations, or markdown codeblock wrappers.

JSON Output Schema:
{
    "summary": "<Concise summary of the key conversation points>",
    "category": "<One of: Project, Academic, Task, Reminder, Decision, Idea, Person, Event, General>",
    "importance": <Integer score from 1 to 10 based on urgency, commitments, decisions, or deadlines>,
    "tasks": [
        {
            "task": "<Actionable task description>",
            "person": "<SPEAKER label or person name if identifiable, otherwise null>",
            "deadline": "<Explicit or inferable deadline string, or null>",
            "completed": false
        }
    ],
    "decisions": ["<List of explicitly confirmed decisions made during conversation>"],
    "people": ["<List of speaker labels or individuals mentioned>"],
    "deadlines": ["<List of explicit deadlines mentioned>"]
}

Rules:
1. "category" MUST be exactly one of: Project, Academic, Task, Reminder, Decision, Idea, Person, Event, General.
2. "importance" MUST be an integer between 1 and 10 (1-2: Very low, 3-4: Low, 5-6: Moderate, 7-8: Important, 9-10: Highly important).
3. Do NOT invent tasks, decisions, or deadlines that are not directly supported by the transcript.
4. Output strict, valid JSON only.
"""

class GemmaAnalyzer:
    """
    Interfaces with locally running Ollama engine to analyze conversations.
    """
    def __init__(self, host: str = None, model_name: str = None):
        self.host = host or config.OLLAMA_HOST
        self.model_name = model_name or config.OLLAMA_MODEL
        self.client = ollama.Client(host=self.host)

    def analyze_transcript(self, transcript_text: str) -> dict[str, Any]:
        """
        Sends formatted transcript to local Gemma model and parses structured JSON memory output.
        """
        if not transcript_text.strip():
            return self._fallback_result("Empty conversation transcript.")

        user_prompt = f"Transcript:\n{transcript_text}\n\nExtract structured memory JSON:"

        start_time = time.time()
        
        try:
            logger.info(f"Querying local LLM '{self.model_name}' via Ollama...")
            # Try calling Ollama. We set num_gpu: 0 to force CPU inference for Gemma, preventing CUDA host buffer collisions with Whisper Large.
            try:
                response = self.client.generate(
                    model=self.model_name,
                    prompt=f"{SYSTEM_PROMPT}\n\n{user_prompt}",
                    options={
                        "temperature": 0.1,
                        "top_p": 0.9,
                        "num_gpu": 0
                    }
                )
            except Exception as first_err:
                logger.warning(f"Default Ollama call failed ({first_err}). Retrying with explicit CPU offload (num_gpu=0)...")
                response = self.client.generate(
                    model=self.model_name,
                    prompt=f"{SYSTEM_PROMPT}\n\n{user_prompt}",
                    options={
                        "temperature": 0.1,
                        "top_p": 0.9,
                        "num_gpu": 0
                    }
                )
            
            raw_output = response.get("response", "")
            inference_time = time.time() - start_time
            logger.info(f"LLM inference completed in {inference_time:.2f}s.")
            
            parsed = self._clean_and_parse_json(raw_output)
            parsed["inference_time_seconds"] = round(inference_time, 2)
            return parsed

        except Exception as e:
            logger.error(f"Error communicating with Ollama service: {e}")
            return self._fallback_result(f"LLM service error: {e}", transcript_text=transcript_text)

    def _clean_and_parse_json(self, text: str) -> dict[str, Any]:
        """
        Cleans markdown wrappers and safely parses JSON response.
        """
        cleaned = text.strip()
        # Remove ```json ... ``` codeblocks if present
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
            cleaned = re.sub(r"\s*```$", "", cleaned)

        try:
            data = json.loads(cleaned)
            return self._validate_and_normalize(data)
        except json.JSONDecodeError:
            # Safe recovery attempt using regex matching for JSON block
            json_match = re.search(r"\{.*\}", cleaned, re.DOTALL)
            if json_match:
                try:
                    data = json.loads(json_match.group(0))
                    return self._validate_and_normalize(data)
                except json.JSONDecodeError:
                    pass
                    
            logger.warning(f"Could not parse valid JSON from LLM output: {cleaned[:200]}")
            return self._fallback_result("JSON parsing failed on LLM output.", raw_output=cleaned)

    def _validate_and_normalize(self, data: dict[str, Any]) -> dict[str, Any]:
        """
        Enforces schema bounds and fallback defaults.
        """
        summary = str(data.get("summary", "Conversation recorded.")).strip()
        
        category = str(data.get("category", "General")).strip().capitalize()
        if category not in config.MEMORY_CATEGORIES:
            category = "General"
            
        try:
            importance = int(data.get("importance", 5))
            importance = max(1, min(10, importance))
        except (ValueError, TypeError):
            importance = 5

        tasks_raw = data.get("tasks", [])
        tasks = []
        if isinstance(tasks_raw, list):
            for t in tasks_raw:
                if isinstance(t, dict):
                    tasks.append({
                        "task": str(t.get("task", "")).strip(),
                        "person": t.get("person"),
                        "deadline": t.get("deadline"),
                        "completed": bool(t.get("completed", False))
                    })
                elif isinstance(t, str) and t.strip():
                    tasks.append({
                        "task": t.strip(),
                        "person": None,
                        "deadline": None,
                        "completed": False
                    })

        decisions = [str(d).strip() for d in data.get("decisions", []) if str(d).strip()] if isinstance(data.get("decisions"), list) else []
        people = [str(p).strip() for p in data.get("people", []) if str(p).strip()] if isinstance(data.get("people"), list) else []
        deadlines = [str(dl).strip() for dl in data.get("deadlines", []) if str(dl).strip()] if isinstance(data.get("deadlines"), list) else []

        return {
            "summary": summary,
            "category": category,
            "importance": importance,
            "tasks": tasks,
            "decisions": decisions,
            "people": people,
            "deadlines": deadlines,
            "parse_success": True
        }

    def _fallback_result(self, error_message: str, raw_output: str = "", transcript_text: str = "") -> dict[str, Any]:
        return {
            "summary": f"Transcript processed (Auto-generated fallback due to: {error_message})",
            "category": "General",
            "importance": 5,
            "tasks": [],
            "decisions": [],
            "people": [],
            "deadlines": [],
            "parse_success": False,
            "error": error_message,
            "raw_output": raw_output,
            "inference_time_seconds": 0.0
        }
