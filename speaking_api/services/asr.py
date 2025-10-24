from __future__ import annotations

import asyncio
import os
import tempfile
from pathlib import Path
from threading import Lock
from typing import Tuple

import requests
from faster_whisper import WhisperModel

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

_MODEL: WhisperModel | None = None
_MODEL_LOCK = Lock()


def _download_audio(url: str) -> Path:
    response = requests.get(url, stream=True, timeout=60)
    response.raise_for_status()

    suffix = Path(url).suffix or ".mp3"
    content_type = response.headers.get("content-type", "")
    if "wav" in content_type:
        suffix = ".wav"
    elif "m4a" in content_type:
        suffix = ".m4a"
    elif "ogg" in content_type:
        suffix = ".ogg"

    fd, path = tempfile.mkstemp(suffix=suffix)
    with os.fdopen(fd, "wb") as handle:
        for chunk in response.iter_content(chunk_size=8192):
            if chunk:
                handle.write(chunk)
    return Path(path)


def _get_model() -> WhisperModel:
    global _MODEL
    if _MODEL is None:
        with _MODEL_LOCK:
            if _MODEL is None:
                model_size = os.getenv("WHISPER_MODEL", "small")
                device = os.getenv("WHISPER_DEVICE", "cpu")
                compute_type = os.getenv("WHISPER_COMPUTE_TYPE", "int8")
                _MODEL = WhisperModel(model_size, device=device, compute_type=compute_type)
    return _MODEL


def _run_asr(url: str) -> Tuple[str, str | None]:
    audio_path = _download_audio(url)
    try:
        model = _get_model()
        segments, info = model.transcribe(
            str(audio_path),
            vad_filter=True,
            beam_size=5,
        )
        transcript = " ".join(seg.text.strip() for seg in segments).strip()
        language = getattr(info, "language", None)
        return transcript, language
    finally:
        try:
            audio_path.unlink()
        except FileNotFoundError:
            pass


async def transcribe_audio(audio_url: str) -> Tuple[str, str | None]:
    return await asyncio.to_thread(_run_asr, audio_url)
    # return asyncio.to_thread(_run_asr, audio_url)
