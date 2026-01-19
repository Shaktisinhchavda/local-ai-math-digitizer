import streamlit as st
import pytesseract
from PIL import Image
import cv2
import numpy as np
import re
import requests
import json



# STEP 1: NOISE REMOVAL

def remove_noise(text):
    cleaned = []

    instruction_phrases = [
        "answer all",
        "write your",
        "responses",
        "questions where",
        "numerical answer",
        "appropriate working",
        "drawn to scale"
    ]

    for line in text.split("\n"):
        line = line.strip()
        if not line:
            continue

        lower = line.lower()

        if any(p in lower for p in instruction_phrases):
            continue
        if "do not write" in lower:
            continue
        if "page" in lower and any(c.isdigit() for c in lower):
            continue

        cleaned.append(line)

    return "\n".join(cleaned)


# STEP 2: QUESTION SEGMENTATION

def segment_questions(cleaned_text):
    lines = [l.strip() for l in cleaned_text.split("\n") if l.strip()]

    questions = []
    current_question_number = None
    context_lines = []
    current_subquestion = None  # NEW

    for line in lines:
        lower = line.lower()

        # Detect main question number
        if current_question_number is None:
            match = re.search(r"\d+", line)
            if match:
                current_question_number = match.group()
                continue

        #Detect sub-question start (i., ii., a., b.)
        sub_match = re.match(r"^([a-z]|i{1,3})\.", lower)
        if sub_match and current_question_number:
            sub = sub_match.group(1)
            text = line.split(".", 1)[1].strip()

            current_subquestion = {
                "question_number": f"{current_question_number}{sub}",
                "context": " ".join(context_lines),
                "text_content": text,
                "marks": None
            }
            questions.append(current_subquestion)
            continue

        # Append continuation lines to active sub-question
        if current_subquestion:
            current_subquestion["text_content"] += " " + line
            continue

        # Otherwise → context
        if current_question_number:
            context_lines.append(line)

    # Fallback: no sub-questions at all
    if current_question_number and not questions:
        questions.append({
            "question_number": current_question_number,
            "context": "",
            "text_content": " ".join(context_lines),
            "marks": None
        })

    return questions



# STEP 3: LLM PROMPT

def build_prompt(q):
    return f"""
You are a system that converts OCR-extracted math exam questions into
clean, structured, editable data.

CONTEXT (may contain OCR errors):
{q["context"]}

QUESTION TEXT (may contain OCR errors):
{q["text_content"]}

TASK (STRICT):
1. Correct OCR errors while preserving the original meaning.
2. DO NOT solve the question.
3. DO NOT derive, transform, or infer any equations.
4. NEVER introduce new mathematical symbols, equations, variables,
   derivatives, constants, or steps that are not explicitly written.
5. Produce clean, readable English for the question text.
6. Extract mathematical expressions into LaTeX ONLY if they are
   explicitly present in the text.
7. If no clear formula exists, use a minimal symbolic expression
   such as: y = F(x).
8. LaTeX must contain ONLY math symbols, variables, and operators.
9. NEVER include English words inside LaTeX.
10. Escape ALL LaTeX backslashes using double backslashes (\\\\).
11. Return ONLY valid JSON. No extra text.

STRICT JSON FORMAT:
{{
  "question_number": "{q["question_number"]}",
  "marks": null,
  "text_content": "<cleaned question text>",
  "latex_snippet": "<minimal LaTeX math only>",
  "answer": null
}}
"""



# STEP 3: OLLAMA CHAT API

def call_ollama(prompt):
    url = "http://localhost:11434/api/chat"

    payload = {
        "model": "qwen2.5:7b",
        "messages": [
            {"role": "system", "content": "You must output valid JSON only."},
            {"role": "user", "content": prompt}
        ],
        "format": "json",
        "stream": False
    }

    response = requests.post(url, json=payload)
    response.raise_for_status()
    return response.json()["message"]["content"]


