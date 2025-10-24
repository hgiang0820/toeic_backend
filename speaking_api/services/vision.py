from __future__ import annotations

import base64
import json
import mimetypes
import os
import re
from typing import Dict, Optional

import requests
import google.generativeai as genai


_IMAGE_REGEX = re.compile(r"(https?://\S+\.(?:png|jpg|jpeg|gif|webp))", re.IGNORECASE)
_VISION_MODEL: Optional[genai.GenerativeModel] = None


def extract_image_url(text: str) -> Optional[str]:
    match = _IMAGE_REGEX.search(text)
    return match.group(1) if match else None


def _get_mime_type(url: str, content_type_header: str) -> str:
    if content_type_header:
        content_type = content_type_header.split(";", 1)[0].strip().lower()
        if content_type.startswith("image/"):
            return content_type

    guessed, _ = mimetypes.guess_type(url)
    if guessed and guessed.startswith("image/"):
        return guessed
    return "image/jpeg"


def _download_image(url: str) -> tuple[str, str]:
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    content_type = response.headers.get("content-type", "")
    mime_type = _get_mime_type(url, content_type)
    encoded = base64.b64encode(response.content).decode("ascii")
    return encoded, mime_type


def _get_model() -> genai.GenerativeModel:
    global _VISION_MODEL
    if _VISION_MODEL is not None:
        return _VISION_MODEL

    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("GOOGLE_API_KEY is not configured for image evaluation")

    genai.configure(api_key=api_key)
    model_name = os.getenv("GEMINI_VISION_MODEL", os.getenv("GEMINI_MODEL", "gemini-2.5-flash-lite"))
    _VISION_MODEL = genai.GenerativeModel(model_name)
    return _VISION_MODEL


def match_image_with_transcript(url: str, transcript: str, max_score: int = 3) -> Dict[str, object]:
    if not transcript.strip():
        return {
            "score": 0,
            "feedback": "Transcript empty; cannot compare with image.",
            "caption": None,
            "similarity": 0.0,
        }

    image_data, mime_type = _download_image(url)
    prompt = (
        "You are validating whether a student's spoken answer matches the provided image. "
        "Caption the image succinctly, estimate the semantic similarity (0.0-1.0) between the image and the transcript, "
        "and assign an integer score from 0 to {max_score}.")

    model = _get_model()
    try:
        response = model.generate_content(
            [
                {
                    "role": "user",
                    "parts": [
                        {"text": prompt.format(max_score=max_score)},
                        {
                            "inline_data": {
                                "mime_type": mime_type,
                                "data": image_data,
                            }
                        },
                        {
                            "text": (
                                "Transcript to compare:\n"
                                f"{transcript}\n\n"
                                "Return ONLY JSON with keys: caption, similarity, score, feedback."
                            )
                        },
                    ],
                }
            ],
            generation_config={
                "temperature": 0.1,
                "response_mime_type": "application/json",
            },
        )
        content = (response.text or "{}").strip()
        payload = json.loads(content)
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"Gemini vision comparison failed: {exc}") from exc

    caption = payload.get("caption") if isinstance(payload, dict) else None
    if caption is not None and not isinstance(caption, str):
        caption = str(caption)

    similarity_raw = payload.get("similarity") if isinstance(payload, dict) else 0.0
    try:
        similarity = max(0.0, min(float(similarity_raw), 1.0))
    except (TypeError, ValueError):
        similarity = 0.0

    score_raw = payload.get("score") if isinstance(payload, dict) else 0
    try:
        score = int(round(float(score_raw)))
    except (TypeError, ValueError):
        score = 0
    score = max(0, min(score, max_score))

    feedback = payload.get("feedback") if isinstance(payload, dict) else ""
    if not isinstance(feedback, str) or not feedback.strip():
        feedback = (
            "Partial match. Mention the key elements visible in the image."
            if similarity >= 0.5
            else "Low match. The answer does not describe the image."
        )

    return {
        "score": score,
        "feedback": feedback,
        "caption": caption,
        "similarity": similarity,
    }

