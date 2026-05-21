import os
import whisperx
from faster_whisper import WhisperModel

device = "cpu"

def process_podcast(audio_path, podcast_id):

    # -------------------------
    # 1️⃣ Transcription (faster-whisper)
    # -------------------------
    whisper_model = WhisperModel("base", device=device)

    segments, info = whisper_model.transcribe(audio_path)

    result_segments = []
    for segment in segments:
        result_segments.append({
            "start": segment.start,
            "end": segment.end,
            "text": segment.text
        })

    # -------------------------
    # 2️⃣ Alignment (optional)
    # -------------------------
    alignment_ok = False
    result_aligned = {"segments": result_segments, "language": info.language}

    try:
        model_a, metadata = whisperx.load_align_model(
            language_code=info.language,
            device=device,
        )

        result_aligned = whisperx.align(
            result_segments,
            model_a,
            metadata,
            audio_path,
            device,
        )
        alignment_ok = True
    except Exception as exc:
        print(f"Alignment unavailable, continuing without word timestamps: {exc}")

    # -------------------------
    # 3️⃣ Speaker Diarization (optional, lazy import)
    # -------------------------
    result_with_speakers = result_aligned

    try:
        from whisperx.diarize import DiarizationPipeline

        hf_token = os.getenv("HF_TOKEN")
        if hf_token and alignment_ok:
            diarize_model = DiarizationPipeline(token=hf_token, device=device)
            diarize_segments = diarize_model(audio_path)
            result_with_speakers = whisperx.assign_word_speakers(
                diarize_segments,
                result_aligned
            )
    except Exception as exc:
        print(f"Diarization unavailable, continuing without speaker labels: {exc}")

    # -------------------------
    # 4️⃣ Build utterances
    # -------------------------
    utterances = []

    for segment in result_with_speakers["segments"]:
        utterances.append({
            "speaker": segment.get("speaker", "UNKNOWN"),
            "start": segment["start"],
            "end": segment["end"],
            "text": segment["text"]
        })

    return utterances