# TOEIC Speaking API (Gemini)

FastAPI backend that scores TOEIC Speaking answers by:

1. Downloading the learner's audio from `audio_url`.
2. Transcribing with `faster-whisper`.
3. If the prompt contains an image URL, generating a caption and measuring how well the speech matches the picture.
4. Asking Gemini for grammar, vocabulary, pronunciation, and fluency feedback.

## Run locally

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn speaking_api.main:app --reload --port 8001
```

Example request:

```bash
curl -X POST http://localhost:8001/api/speaking/submit \
  -H "Content-Type: application/json" \
  -d '{
        "question": "Describe the picture: https://.../prompt.jpg",
        "audio_url": "https://.../answer.wav",
        "max_score": 5
      }'
```

If the `question` includes an image URL, the API will caption it with BLIP, compare the speech transcript against that caption, and adjust the final `score`/`feedback` to reflect how well the answer matches the picture.

## Environment

- `GOOGLE_API_KEY` (required)
- `GEMINI_MODEL` (optional, default `gemini-1.5-flash`)
- `WHISPER_MODEL` (optional, default `small`)
- `WHISPER_DEVICE` (optional, default `cpu`)
- `WHISPER_COMPUTE_TYPE` (optional, default `int8`)

Make sure `ffmpeg` is installed so whisper can read audio containers.
