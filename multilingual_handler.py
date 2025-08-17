#!/usr/bin/env python3
"""
AZ/EN language router for RAG:
- Detect language (langdetect)
- If AZ, translate to EN before embedding (hook function)
- Translate answer back to AZ if needed (hook)
Note: Plug in your preferred translator (e.g., transformers MarianMT).
"""
from langdetect import detect
from typing import Tuple

def dummy_translate(text: str, src: str, tgt: str) -> str:
    # Placeholder: swap with real translator (e.g., Helsinki-NLP/opus-mt-az-en)
    return text  # no-op

def ensure_english(user_text: str) -> Tuple[str, dict]:
    lang = "az" if user_text and detect(user_text).startswith("az") else "en"
    meta = {"input_lang": lang}
    if lang == "az":
        meta["translated"] = True
        return dummy_translate(user_text, "az", "en"), meta
    return user_text, meta

def reply_in_user_lang(answer_en: str, meta: dict) -> str:
    if meta.get("input_lang") == "az":
        return dummy_translate(answer_en, "en", "az")
    return answer_en

if __name__ == "__main__":
    s = "Bu müqavilədə cərimə şərtləri varmı?"
    en, m = ensure_english(s)
    print("EN:", en, "| meta:", m)
    print("Back:", reply_in_user_lang("Yes, see Article 5.", m))
