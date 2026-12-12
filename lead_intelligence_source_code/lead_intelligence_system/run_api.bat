@echo off
python -m pip install -r requirements.txt
uvicorn api:app --reload
