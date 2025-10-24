# from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from speaking_api.services.asr import transcribe_audio
from speaking_api.services.gemini import evaluate_speaking
from speaking_api.services.vision import extract_image_url, match_image_with_transcript


app = FastAPI(title="TOEIC Speaking (Gemini)")


class SpeakingRequest(BaseModel):
    question: str
    audio_url: str
    max_score: int


# class SpeakingResponse(BaseModel):
#     transcript: str
#     score: float
#     feedback: str
#     caption: str | None = None
#     similarity: float | None = None


# @app.post("/api/speaking/submit", response_model=SpeakingResponse)
# async def submit_speaking(req: SpeakingRequest) -> SpeakingResponse:
#     transcript, _ = await transcribe_audio(req.audio_url)
#     if not transcript:
#         raise HTTPException(status_code=422, detail="Could not transcribe the audio")

#     try:
#         evaluation = await score_with_gemini(
#             question=req.question,
#             transcript=transcript,
#             max_score=req.max_score,
#         )
#     except RuntimeError as exc:
#         raise HTTPException(status_code=500, detail=str(exc)) from exc

#     image_url = extract_image_url(req.question)
#     if image_url:
#         image_eval = match_image_with_transcript(image_url, transcript, req.max_score)
#         combined_feedback = (
#             f"Image match: {image_eval['feedback']}\n\nSpeech feedback: {evaluation['feedback']}"
#         )
#         return SpeakingResponse(
#             transcript=transcript,
#             score=image_eval["score"],
#             feedback=combined_feedback,
#             caption=image_eval.get("caption"),
#             similarity=image_eval.get("similarity"),
#         )

#     return SpeakingResponse(transcript=transcript, **evaluation)


@app.post("/api/speaking/submit")
async def submit_speaking(req: SpeakingRequest):
    transcript, _ = await transcribe_audio(req.audio_url)
    if not transcript:
        raise HTTPException(status_code=422, detail="Could not transcribe the audio")

    # transcript = transcribe_audio(req.audio_url)

    evaluation = evaluate_speaking(req.question, transcript, req.max_score)
    grammar_feedback = evaluation.get("grammar_feedback", "No grammar feedback")

    image_url = extract_image_url(req.question)
    if image_url:
        try:
            image_eval = match_image_with_transcript(image_url, transcript, req.max_score)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Image judging failed: {exc}") from exc

        evaluation["score"] = image_eval.get("score", evaluation.get("score", 0))
        evaluation["feedback"] = image_eval.get("feedback", evaluation.get("feedback", "No feedback"))
        evaluation["image_feedback"] = image_eval.get("feedback")
        evaluation["image_caption"] = image_eval.get("caption")
        evaluation["image_similarity"] = image_eval.get("similarity")

    response = {
        "score": evaluation.get("score", 0),
        "transcript": transcript,
        "feedback": evaluation.get("feedback", "No feedback"),
        "grammar_feedback": grammar_feedback,
    }
    # if evaluation.get("image_feedback"):
    #     response["image_feedback"] = evaluation["image_feedback"]
    # if evaluation.get("image_caption"):
    #     response["image_caption"] = evaluation["image_caption"]
    # similarity = evaluation.get("image_similarity")
    # if similarity is not None:
    #     response["image_similarity"] = similarity
    return response


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}
