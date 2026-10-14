import pytest
from stt.whisper_engine import TranscriptSegment
from diarization.pyannote_engine import SpeakerSegment
from pipeline.align import align_transcript_and_diarization

def test_alignment_basic():
    transcript = [
        TranscriptSegment(start=0.0, end=4.0, text="We need to finish the rover report."),
        TranscriptSegment(start=4.5, end=8.0, text="I will complete the simulation results tonight."),
        TranscriptSegment(start=8.2, end=11.0, text="Send them to me before 10 AM.")
    ]

    diarization = [
        SpeakerSegment(speaker="SPEAKER_00", start=0.0, end=4.2),
        SpeakerSegment(speaker="SPEAKER_01", start=4.3, end=8.1),
        SpeakerSegment(speaker="SPEAKER_00", start=8.1, end=11.5)
    ]

    aligned = align_transcript_and_diarization(transcript, diarization)

    assert len(aligned) == 3
    assert aligned[0].speaker == "SPEAKER_00"
    assert aligned[0].text == "We need to finish the rover report."
    assert aligned[1].speaker == "SPEAKER_01"
    assert aligned[1].text == "I will complete the simulation results tonight."
    assert aligned[2].speaker == "SPEAKER_00"
    assert aligned[2].text == "Send them to me before 10 AM."

def test_alignment_empty_diarization():
    transcript = [
        TranscriptSegment(start=0.0, end=4.0, text="Hello world.")
    ]

    aligned = align_transcript_and_diarization(transcript, [])
    assert len(aligned) == 1
    assert aligned[0].speaker == "SPEAKER_00"
    assert aligned[0].text == "Hello world."

def test_alignment_merging_same_speaker():
    transcript = [
        TranscriptSegment(start=0.0, end=2.0, text="First line."),
        TranscriptSegment(start=2.5, end=4.0, text="Second line from same speaker.")
    ]

    diarization = [
        SpeakerSegment(speaker="SPEAKER_00", start=0.0, end=5.0)
    ]

    aligned = align_transcript_and_diarization(transcript, diarization)
    assert len(aligned) == 1
    assert aligned[0].speaker == "SPEAKER_00"
    assert aligned[0].text == "First line. Second line from same speaker."
