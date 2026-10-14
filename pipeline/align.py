import logging
from dataclasses import dataclass
from stt.whisper_engine import TranscriptSegment
from diarization.pyannote_engine import SpeakerSegment

logger = logging.getLogger(__name__)

@dataclass
class AlignedUtterance:
    speaker: str
    start_time: float
    end_time: float
    text: str

    def to_formatted_line(self) -> str:
        return f"{self.speaker}: \"{self.text}\""

def align_transcript_and_diarization(
    transcript_segments: list[TranscriptSegment],
    speaker_segments: list[SpeakerSegment],
    default_speaker: str = "SPEAKER_00"
) -> list[AlignedUtterance]:
    """
    Aligns Whisper transcript segments with Pyannote speaker diarization intervals.
    Algorithm: For each transcript segment, calculates timestamp overlap duration with all speaker turns,
    and assigns the speaker with the maximum overlapping duration.
    
    Args:
        transcript_segments: List of TranscriptSegment objects from STT.
        speaker_segments: List of SpeakerSegment objects from Diarization.
        default_speaker: Fallback speaker label if no overlap is detected.
        
    Returns:
        List of AlignedUtterance objects.
    """
    if not transcript_segments:
        return []
        
    if not speaker_segments:
        logger.warning("No speaker diarization segments provided. Assigning default speaker to all text.")
        return [
            AlignedUtterance(
                speaker=default_speaker,
                start_time=t.start,
                end_time=t.end,
                text=t.text
            )
            for t in transcript_segments
        ]

    aligned_utterances = []

    for t in transcript_segments:
        best_speaker = None
        max_overlap = 0.0

        for s in speaker_segments:
            # Overlap interval bounds
            overlap_start = max(t.start, s.start)
            overlap_end = min(t.end, s.end)
            overlap_duration = max(0.0, overlap_end - overlap_start)

            if overlap_duration > max_overlap:
                max_overlap = overlap_duration
                best_speaker = s.speaker

        # Fallback if no overlap found (e.g. slight timing gap or edge case)
        if best_speaker is None:
            # Find nearest speaker segment by distance to mid-point
            t_mid = (t.start + t.end) / 2.0
            best_speaker = min(
                speaker_segments,
                key=lambda s: min(abs(t_mid - s.start), abs(t_mid - s.end))
            ).speaker

        aligned_utterances.append(
            AlignedUtterance(
                speaker=best_speaker,
                start_time=t.start,
                end_time=t.end,
                text=t.text
            )
        )

    # Merge consecutive utterances from the same speaker if appropriate
    merged_utterances = _merge_consecutive_speaker_utterances(aligned_utterances)

    return merged_utterances

def _merge_consecutive_speaker_utterances(
    utterances: list[AlignedUtterance]
) -> list[AlignedUtterance]:
    """
    Merges adjacent utterances from the exact same speaker when the time gap between them is small.
    """
    if not utterances:
        return []

    merged = []
    current = utterances[0]

    for next_utt in utterances[1:]:
        # Merge if same speaker and gap < 1.5s
        if next_utt.speaker == current.speaker and (next_utt.start_time - current.end_time) <= 1.5:
            current = AlignedUtterance(
                speaker=current.speaker,
                start_time=current.start_time,
                end_time=next_utt.end_time,
                text=f"{current.text} {next_utt.text}"
            )
        else:
            merged.append(current)
            current = next_utt

    merged.append(current)
    return merged
