from fastapi import FastAPI
from pydantic import BaseModel
from typing import Optional
from ml_service import classify_text

app = FastAPI(title="news-ml API", version="0.1.0")

class Req(BaseModel):
    title: str
    body: Optional[str] = None
    lang: Optional[str] = None

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/classify")
def classify(req: Req):
    res = classify_text(req.title, req.body)
    res["lang"] = req.lang
    return res
