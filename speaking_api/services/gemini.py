from __future__ import annotations

import json
import os
from typing import Dict, List

from dotenv import load_dotenv
import google.generativeai as genai

load_dotenv()

SYSTEM_PROMPT = (
    "You are a strict, fair TOEIC Speaking rater. "
    "Follow all rubric instructions precisely and respond ONLY with JSON."
)

BASE_PROMPT_TEMPLATE = """
You are a strict TOEIC Speaking rater. Score only what is spoken in the student’s response. Do not invent content or intentions not present in the answer. Use American English pronunciation and conventions as the reference.

Task type & constraints come from the QUESTION. Infer the expected speaking format (e.g., read aloud, describe a picture, respond to questions, propose a solution, express an opinion) and any explicit constraints (time length, number of reasons, register, clarity, detail).

RUBRIC (0–5 each; allow half-points internally, then we will round in the final integer score):
1) Task Fulfillment & Relevance — addresses ALL required points; stays on topic; provides sufficient detail or reasoning; audience/tone fit; follows the specific speaking task instructions.
2) Fluency & Coherence — smooth delivery, appropriate pacing, logical flow, minimal hesitation/fillers, clear progression of ideas.
3) Grammar & Accuracy — verb tense, agreement, word forms, sentence boundaries; errors should not obscure meaning.
4) Vocabulary & Word Choice — range, appropriateness, precision, collocations, avoidance of repetition or vague words.
5) Pronunciation & Intonation — comprehensibility, stress, rhythm, intonation patterns, natural phrasing (American English reference).

WEIGHTS for overall score:
- Task Fulfillment 0.25
- Fluency 0.25
- Grammar 0.20
- Vocabulary 0.15
- Pronunciation 0.15

LENGTH: If the question specifies a time length (e.g., “30–45 seconds”, “at least 3 sentences”), check strictly (±10% tolerance). If not specified, report estimated length (in seconds or sentences) but do not penalize length alone.

ERROR FEEDBACK: Provide up to 8 concrete, high-impact issues. For each, include a short quote (≤ 8 words) from the answer, classify the issue, and propose a concise fix or improved phrasing. Prefer recurring patterns.

OUTPUT FORMAT — return ONLY valid JSON (no prose, no markdown). Adhere exactly to this schema (types and field names):

{{
  "score": <integer 0..{max_score}>,
  "subscores": {{
    "task_fulfillment": <number>,
    "fluency_coherence": <number>,
    "grammar_accuracy": <number>,
    "vocabulary": <number>,
    "pronunciation_intonation": <number>
  }},
  "length_estimate": "<integer seconds or sentences>",
  "met_requirements": <boolean>,
  "missing_requirements": ["<string>", ...],
  "feedback": "<3–5 sentences of holistic, actionable feedback tailored to the requirement>",
  "issues": [
    {{
      "type": "fluency" | "pronunciation" | "grammar" | "vocabulary" | "task",
      "quote": "<short excerpt from the answer>",
      "suggestion": "<concise fix or improved phrasing>"
    }}
  ]
}}

SCORING PROCEDURE:
- Compute each rubric score (0–5 with one decimal).
- Weighted overall = 0.25*Task + 0.25*Fluency + 0.20*Grammar + 0.15*Vocabulary + 0.15*Pronunciation.
- Scale to 0..{max_score}: overall_scaled = (overall / 5) * {max_score}.
- Round to nearest integer; clamp to [0, {max_score}] → output as "score".
- Set "met_requirements" = false if ANY explicit requirement is missing (also list each in "missing_requirements").

Now evaluate the following:

QUESTION:
{question}

STUDENT_ANSWER:
{transcript}
"""

# BẮT ĐẦU SỬA LẠI TỪ ĐÂY
def _error(transcript: str, feedback: str, grammar: str | None = None) -> Dict[str, str]:
    grammar_feedback = grammar if grammar is not None else feedback
    return {
        "score": 0,
        "transcript": transcript,
        "feedback": feedback,
        "grammar_feedback": grammar_feedback,
    }


def _format_grammar(result: Dict) -> str:
    issues = result.get("issues") if isinstance(result, dict) else []
    grammar_items = [
        item for item in issues
        if isinstance(item, dict) and (item.get("type", "").lower() == "grammar")
    ]

    if grammar_items:
        lines: List[str] = ["Grammar issues detected:"]
        for idx, item in enumerate(grammar_items, start=1):
            parts: List[str] = []
            quote = (item.get("quote") or "").strip()
            detail = (item.get("issue") or item.get("detail") or item.get("type") or "").strip()
            suggestion = (item.get("suggestion") or "").strip()
            if quote:
                parts.append(f'"{quote}"')
            if detail:
                parts.append(detail)
            if suggestion:
                parts.append(f"Suggestion: {suggestion}")
            if parts:
                lines.append(f"{idx}. " + " — ".join(parts))
        return "\n".join(lines)

    subscores = result.get("subscores") if isinstance(result, dict) else {}
    grammar_score = None
    if isinstance(subscores, dict):
        grammar_score = (
            subscores.get("grammar_accuracy")
            or subscores.get("grammar")
            or subscores.get("grammar_mechanics")
        )
    if grammar_score is not None:
        return "No major grammar issues detected."
    return "No major grammar issues detected."


def _get_model() -> genai.GenerativeModel:
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("GOOGLE_API_KEY is not configured")

    genai.configure(api_key=api_key)
    model_name = os.getenv("GEMINI_MODEL", "gemini-2.5-flash-lite")
    return genai.GenerativeModel(model_name, system_instruction=SYSTEM_PROMPT)


def evaluate_speaking(question: str, transcript: str, max_score: int):
    if not transcript or not transcript.strip():
        return _error(
            transcript,
            "No response provided. Please record your answer to receive an evaluation.",
            "No answer provided to check.",
        )

    try:
        model = _get_model()
    except RuntimeError as exc:
        message = str(exc)
        return _error(transcript, message, message.replace("Evaluation", "Grammar check"))

    prompt = BASE_PROMPT_TEMPLATE.format(
        question=question,
        transcript=transcript,
        max_score=max_score,
    )

    try:
        response = model.generate_content(
            [
                {
                    "role": "user",
                    "parts": [{"text": prompt}],
                }
            ],
            generation_config={
                "temperature": 0.2,
                "response_mime_type": "application/json",
            },
        )
        content = (response.text or "{}").strip()
        result = json.loads(content)
    except Exception as exc:  # noqa: BLE001
        message = f"Evaluation failed: {exc}"
        return _error(transcript, message, message.replace("Evaluation", "Grammar check"))

    score_raw = result.get("score", 0)
    try:
        score = int(round(float(score_raw)))
    except (TypeError, ValueError):
        score = 0

    feedback = result.get("feedback", "No feedback provided.")
    if not isinstance(feedback, str):
        feedback = str(feedback)

    return {
        "score": score,
        "transcript": transcript,
        "feedback": feedback,
        "grammar_feedback": _format_grammar(result),
    }













# from __future__ import annotations

# import asyncio
# import json
# import os

# from dotenv import load_dotenv
# import google.generativeai as genai

# load_dotenv()

# SYSTEM_PROMPT = (
#     "You are an ETS TOEIC Speaking examiner. "
#     "Judge grammar, vocabulary, pronunciation, and fluency before giving the final score. "
#     "Respond only with JSON."
# )


# def _call_gemini(question: str, transcript: str, max_score: int) -> dict:
#     api_key = os.getenv("GOOGLE_API_KEY")
#     if not api_key:
#         raise RuntimeError("GOOGLE_API_KEY is not configured")

#     genai.configure(api_key=api_key)
#     model_name = os.getenv("GEMINI_MODEL", "gemini-1.5-flash")
#     model = genai.GenerativeModel(model_name, system_instruction=SYSTEM_PROMPT)
#     response = model.generate_content(
#         [
#             {
#                 "role": "user",
#                 "parts": [
#                     {
#                         "text": (
#                             "Grade this TOEIC Speaking answer.\n"
#                             f"Question: {question}\n"
#                             f"Transcript: {transcript}\n"
#                             "Evaluate grammar, vocabulary, pronunciation, and fluency, then provide a single overall score.\n"
#                             f"Return JSON with keys: score (0-{max_score}) and feedback.\n"
#                             "In feedback, mention each of the four categories briefly."
#                         )
#                     }
#                 ],
#             }
#         ],
#         generation_config={
#             "temperature": 0.2,
#             "response_mime_type": "application/json",
#         },
#     )

#     data = json.loads(response.text or "{}")

#     score = float(data.get("score", 0))
#     score = max(0.0, min(score, float(max_score)))
#     feedback = str(data.get("feedback", "")) or "No feedback returned."

#     return {
#         "score": score,
#         "feedback": feedback,
#     }


# async def score_with_gemini(question: str, transcript: str, max_score: int) -> dict:
#     return await asyncio.to_thread(_call_gemini, question, transcript, max_score)
