#  Local AI Math Exam Digitizer


##  Setup Guide

### 1. Clone the repository
git clone:  https://github.com/Shaktisinhchavda/local-ai-math-digitizer.git


### 2. Create and activate a virtual environment
python -m venv venv
venv\Scripts\activate      


### 3. Install Python dependencies
pip install -r requirements.txt


### 4. Pull the Ollama model (exact model used)
ollama pull qwen2.5:7b


### 5. Start the application
streamlit run app.py


---

##  Logic Explanation – Question Splitting

Question splitting is handled using a deterministic, rule-based approach rather than relying solely on the language model. After OCR extraction and noise removal, the text is processed line-by-line using regular expressions (Regex) to identify main question numbers and sub-question markers. To correctly handle exam questions that span multiple lines, the system tracks the currently active question and appends continuation lines until a new sub-question or question boundary is detected. Shared contextual text is preserved and associated with each related sub-question. This approach ensures reliable and explainable question segmentation even in the presence of OCR line breaks or formatting inconsistencies, while the LLM is used only afterward for text cleanup and LaTeX generation.

## 🛠️ Tech Stack

- Python
- Streamlit
- Tesseract OCR
- Ollama 
- Model: qwen2.5:7b

---
