import json
import os
from typing import Dict, List

from dotenv import load_dotenv
import google.generativeai as genai

load_dotenv()

SYSTEM_PROMPT = (
    "You are a strict, fair TOEIC Writing rater. "
    "Follow all rubric instructions precisely and respond ONLY with JSON."
)

BASE_PROMPT_TEMPLATE = """
You are a strict TOEIC Writing rater. Score only what is written in the student’s answer. Do not invent facts or requirements that are not present in the prompt. Use American English conventions unless the requirement specifies otherwise.

Task type & constraints come from the REQUIREMENT. Infer the expected format (e.g., email with greeting/closing, short essay with intro–body–conclusion, memo, notes) and any explicit constraints (word count range, bullet points to cover, tone/register, audience, purpose, timeframe).

RUBRIC (0–5 each; allow half-points internally, then we will round in the final integer score):
1) Task Fulfillment & Relevance — addresses ALL required points; stays on topic; audience/tone fit; follows any instructions (e.g., include subject line, provide reasons/examples). Penalize adding facts not inferable from the prompt.
2) Organization & Layout — appropriate structure for the task (email parts, paragraphing, logical flow, cohesion, formatting markers like subject/greeting/closing when required).
3) Grammar & Mechanics — tense, agreement, articles/prepositions, punctuation, spelling, capitalization, sentence boundaries.
4) Vocabulary & Word Choice — range, appropriateness, precision, collocations, avoidance of repetition and vague fillers.
5) Sentence Quality & Variety — correctness and variety (simple/compound/complex), avoidance of fragments/run-ons, use of connectors naturally.

WEIGHTS for overall score:
- Task Fulfillment 0.30
- Grammar 0.25
- Vocabulary 0.20
- Organization 0.15
- Sentence Variety 0.10

WORD COUNT: If the requirement states a length (e.g., “at least 120 words”, “100–150 words”, “10 sentences”), check it strictly (±10% tolerance when a range is implied). If no length is stated, report the count but do not penalize length alone.

ERROR FEEDBACK: Provide up to 8 concrete, high-impact issues. For each, include a short quote (≤ 8 words) from the answer, classify the issue, and propose a concise fix or rewrite. Prefer patterns that recur.

OUTPUT FORMAT — return ONLY valid JSON (no prose, no markdown). Adhere exactly to this schema (types and field names):

{{
  "score": <integer 0..{max_score}>,
  "subscores": {{
    "task_fulfillment": <number>,
    "organization_layout": <number>,
    "grammar_mechanics": <number>,
    "vocabulary": <number>,
    "sentence_quality": <number>
  }},
  "word_count": <integer>,
  "met_requirements": <boolean>,
  "missing_requirements": ["<string>", ...],
  "feedback": "<3–5 sentences of holistic, actionable feedback tailored to the requirement>",
  "issues": [
    {{
      "type": "grammar" | "vocabulary" | "task" | "organization" | "sentence",
      "quote": "<short excerpt from the answer>",
      "suggestion": "<concise fix or improved phrasing>"
    }}
  ]
}}


SCORING PROCEDURE:
- Compute each rubric score (0–5 with one decimal).
- Weighted overall = 0.30*Task + 0.25*Grammar + 0.20*Vocabulary + 0.15*Organization + 0.10*Sentence.
- Scale to 0..{max_score}: overall_scaled = (overall / 5) * {max_score}.
- Round to nearest integer; clamp to [0, {max_score}] → output as "score".
- Set "met_requirements" = false if ANY explicit requirement is missing (also list each in "missing_requirements").

Now evaluate the following:

REQUIREMENT:
{requirement}

STUDENT_ANSWER:
{answer}
"""


def _error(feedback: str, grammar: str) -> Dict[str, str]:
    return {"score": 0, "feedback": feedback, "grammar_feedback": grammar}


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
            detail = (item.get("issue") or "").strip()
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
    grammar_score = subscores.get("grammar_mechanics") if isinstance(subscores, dict) else None
    if grammar_score is not None:
        return "No grammar feedback"
    return "No major grammar issues detected."


def _get_model() -> genai.GenerativeModel:
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("GOOGLE_API_KEY is not configured")

    genai.configure(api_key=api_key)
    model_name = os.getenv("GEMINI_MODEL", "gemini-2.5-flash-lite")
    return genai.GenerativeModel(model_name, system_instruction=SYSTEM_PROMPT)


def evaluate_writing(requirement: str, answer: str, max_score: int):
    if not answer or not answer.strip():
        return _error(
            "No response provided. Please write your essay to receive an evaluation.",
            "No answer provided to check.",
        )

    try:
        model = _get_model()
    except RuntimeError as exc:
        message = str(exc)
        return _error(message, message.replace("Evaluation", "Grammar check"))

    prompt = BASE_PROMPT_TEMPLATE.format(
        requirement=requirement,
        answer=answer,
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
        return _error(message, message.replace("Evaluation", "Grammar check"))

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
        "feedback": feedback,
        "grammar_feedback": _format_grammar(result),
    }
