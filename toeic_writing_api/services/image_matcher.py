import re
from typing import Optional

import requests
from PIL import Image
import torch
from sentence_transformers import SentenceTransformer, util
from transformers import BlipForConditionalGeneration, BlipProcessor

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BLIP_PROCESSOR = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
BLIP_MODEL = BlipForConditionalGeneration.from_pretrained(
    "Salesforce/blip-image-captioning-base",
    use_safetensors=True,
).to(DEVICE)
TEXT_MODEL = SentenceTransformer("all-MiniLM-L6-v2")


def extract_image_url(text: str) -> Optional[str]:
    match = re.search(r"(https?://\S+\.(?:png|jpg|jpeg|gif))", text)
    return match.group(1) if match else None


def caption_image(url: str) -> str:
    try:
        response = requests.get(url, stream=True, timeout=30)
        response.raise_for_status()
        # ở ảnh bằng Pillow (PIL) và chuyển thành ảnh RGB
        image = Image.open(response.raw).convert("RGB")

        # tiền xử lý ảnh bằng BLIP_PROCESSOR để tạo input tensor cho model
        inputs = BLIP_PROCESSOR(image, return_tensors="pt").to(DEVICE)

        # gọi BLIP_MODEL (một model caption ảnh) để sinh mô tả văn bản
        tokens = BLIP_MODEL.generate(**inputs, max_new_tokens=30)

        # giải mã token thành text (bỏ kí tự đặc biệt: <PAD>, <EOS>)
        return BLIP_PROCESSOR.decode(tokens[0], skip_special_tokens=True)
    except Exception as exc:
        return f"[Error generating caption: {exc}]"


def match_image_with_text(url: str, answer: str, max_score: int = 3):
    caption = caption_image(url)
    embeddings = TEXT_MODEL.encode([caption, answer], convert_to_tensor=True)
    similarity = util.cos_sim(embeddings[0], embeddings[1]).item()

    score = max(0, min(int(round(similarity * max_score)), max_score))
    feedback = (
        "Excellent match! Strong alignment with the image."
        if similarity > 0.75
        else "Partial match. Some elements fit, but key details are missing."
        if similarity > 0.5
        else "Low match. The answer does not accurately describe the image."
    )

    return {"score": score, "feedback": feedback}
