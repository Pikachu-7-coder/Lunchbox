@echo off
REM Lunchbox AI with offline local SmolVLM OCR (low laptop load).
set "PIPELINE_AI_PROVIDER=smolvlm"
set "SMOLVLM_MODEL=HuggingFaceTB/SmolVLM-500M-Instruct"
set "SMOLVLM_QUANTIZE=none"
set "SMOLVLM_THREADS=4"
set "SMOLVLM_MIN_SIDE=1800"
set "SMOLVLM_MAX_SIDE=2200"
set "SMOLVLM_MAX_NEW_TOKENS=512"
set "HF_HOME=D:\hf_cache"
cd /d "%~dp0"
"C:\Users\ABC\smolvlm-ocr\venv\Scripts\python.exe" -m streamlit run lunchbox\app.py
pause
