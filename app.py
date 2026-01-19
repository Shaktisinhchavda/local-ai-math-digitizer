import streamlit as st
from utils import remove_noise, segment_questions, build_prompt, call_ollama
import pytesseract
from PIL import Image
import cv2
import numpy as np
import re
import requests
import json


# page config
st.set_page_config(page_title="Local AI Math Digitiser", layout="wide")
st.title(" Local AI Math Digitiser")

# SESSION STATE
if "editable_questions" not in st.session_state:
    st.session_state.editable_questions = []


# FILE UPLOAD
uploaded_file = st.file_uploader(
    "Upload a single-page math exam image",
    type=["png", "jpg", "jpeg"]
)

#App_ FUNCTIONS
if uploaded_file:
    # extracting the text from image --------------------------------------------------------
    image = Image.open(uploaded_file)

    st.subheader(" Original Image")
    st.image(image, use_column_width=True)

    img_np = np.array(image)
    gray = cv2.cvtColor(img_np, cv2.COLOR_BGR2GRAY)

    h, w = gray.shape
    cropped = gray[:, int(0.05 * w): int(0.85 * w)]

    processed = cv2.threshold(
        cropped, 0, 255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )[1]

    raw_text = pytesseract.image_to_string(processed)

    st.subheader("Raw OCR Output")
    st.text_area("Raw OCR", raw_text, height=200)

    # removal of noise from the extracted text --------------------------------------------------------
    cleaned_text = remove_noise(raw_text)

    st.subheader(" Cleaned Text")
    st.text_area("Filtered OCR", cleaned_text, height=200)

    # segmentation of questions --------------------------------------------------------
    segmented_questions = segment_questions(cleaned_text)

    st.subheader(" Segmented Questions")
    st.json(segmented_questions)

    
    # LLM processing --------------------------------------------------------
    
    st.subheader(" LLM Processing")

    if st.button("Run LLM (One by One)"):
        final_questions = []

        for q in segmented_questions:
            with st.spinner(f"Processing Question {q['question_number']}..."):
                prompt = build_prompt(q)
                raw_output = call_ollama(prompt)
                structured = json.loads(raw_output)
                final_questions.append(structured)

        st.session_state.editable_questions = final_questions

    
    # HUMAN-IN-THE-LOOP UI --------------------------------------------------------
    
    if st.session_state.editable_questions:
        st.subheader(" Review & Edit")

        for idx, q in enumerate(st.session_state.editable_questions):
            st.markdown(f"### Question {q['question_number']}")

            edited_text = st.text_area(
                "Question Text",
                q["text_content"],
                key=f"text_{idx}",
                height=100
            )
            edited_qno = st.text_input(
                "Question Number",
                q["question_number"],
                key=f"qno_{idx}"
            )

            edited_marks = st.number_input(
                "Marks",
                min_value=0,
                step=1,
                value=q["marks"] if q["marks"] is not None else 0,
                key=f"marks_{idx}"
            )


            edited_latex = st.text_area(
                "LaTeX (Math Only)",
                q["latex_snippet"],
                key=f"latex_{idx}",
                height=80
            )

            st.markdown("**LaTeX Preview:**")
            try:
                st.latex(edited_latex)
            except:
                st.warning("Invalid LaTeX")

            st.session_state.editable_questions[idx]["text_content"] = edited_text
            st.session_state.editable_questions[idx]["latex_snippet"] = edited_latex
            st.session_state.editable_questions[idx]["marks"] = edited_marks
            st.session_state.editable_questions[idx]["question_number"] = edited_qno



            st.divider()

        
        # SAVE JSON --------------------------------------------------------
        st.subheader(" Export")

        if st.button("Save to JSON"):
            output = {
                
                "questions": st.session_state.editable_questions
            }

            json_data = json.dumps(output, indent=2)

            st.download_button(
                label="Download JSON",
                data=json_data,
                file_name="math_exam_output.json",
                mime="application/json"
            )
