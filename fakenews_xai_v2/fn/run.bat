@echo off
pip install -r requirements.txt
if not exist outputs\model.pkl python train.py
python app.py
