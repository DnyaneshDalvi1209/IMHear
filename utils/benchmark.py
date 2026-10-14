import time
import logging
from typing import Any
import psutil
import torch

logger = logging.getLogger(__name__)

class BenchmarkTracker:
    """
    Performance benchmarking profiler for tracking execution latency, RTF, RAM, and GPU VRAM.
    """
    def __init__(self):
        self.step_times: dict[str, float] = {}
        self.total_start_time: float = 0.0
        self.total_end_time: float = 0.0

    def start_total(self):
        self.total_start_time = time.time()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

    def record_step(self, step_name: str, duration_seconds: float):
        self.step_times[step_name] = round(duration_seconds, 3)

    def end_total(self):
        self.total_end_time = time.time()

    def get_summary(self, audio_duration_seconds: float = 0.0) -> dict[str, Any]:
        total_pipeline_time = round(self.total_end_time - self.total_start_time, 3)
        
        rtf = round(total_pipeline_time / audio_duration_seconds, 3) if audio_duration_seconds > 0 else 0.0

        # RAM Usage
        ram_info = psutil.virtual_memory()
        used_ram_mb = round(ram_info.used / (1024 * 1024), 2)
        total_ram_mb = round(ram_info.total / (1024 * 1024), 2)

        # GPU VRAM Usage
        vram_allocated_mb = 0.0
        if torch.cuda.is_available():
            vram_bytes = torch.cuda.max_memory_allocated()
            vram_allocated_mb = round(vram_bytes / (1024 * 1024), 2)

        return {
            "audio_duration_seconds": round(audio_duration_seconds, 2),
            "total_pipeline_time_seconds": total_pipeline_time,
            "real_time_factor": rtf,
            "step_times_seconds": self.step_times,
            "ram_used_mb": used_ram_mb,
            "ram_total_mb": total_ram_mb,
            "vram_peak_allocated_mb": vram_allocated_mb,
            "cuda_available": torch.cuda.is_available()
        }
