from fastapi import FastAPI
from pydantic import BaseModel
from toeic_writing_api.services.gemini import evaluate_writing
from toeic_writing_api.services.image_matcher import extract_image_url, match_image_with_text
# from firebase_admin import firestore, credentials, initialize_app

app = FastAPI(title = 'TOEIC Writing (Gemini)')

class WritingInput(BaseModel):
    # uid: str
    requirement: str
    answer: str
    max_score: int

@app.post("/api/writing/submit")
async def submit_writing(req: WritingInput):
    evaluation = evaluate_writing(req.requirement, req.answer, req.max_score)
    grammar_feedback = evaluation.get("grammar_feedback", "No grammar feedback")

    image_url = extract_image_url(req.requirement)
    if image_url:
        image_eval = match_image_with_text(image_url, req.answer, req.max_score)
        evaluation["score"] = image_eval.get("score", evaluation.get("score", 0))
        evaluation["feedback"] = image_eval.get("feedback", evaluation.get("feedback", "No feedback"))

    return {
        "score": evaluation.get("score", 0),
        "feedback": evaluation.get("feedback", "No feedback"),
        "grammar_feedback": grammar_feedback,
    }
