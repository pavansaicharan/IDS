# Qriocity IDS Project

This repository contains an Intrusion Detection System (IDS) web application and model training utilities built with Python and Flask.

## Project Contents

- `app.py` - Main Flask application.
- `templates/` - HTML templates for the web interface.
- `static/` - Static assets (CSS/JS/images).
- `models/` - Trained model artifacts.
- `train_model.py` - Script to train IDS models.
- `inspect_models.py` - Utility script to inspect model files.
- `requirements.txt` - Python dependencies.

## Setup

1. Create and activate a Python virtual environment.
2. Install dependencies:
   - `pip install -r requirements.txt`
3. Run the app:
   - `python app.py`

## Notes

- Large datasets and generated files are excluded from version control via `.gitignore`.
- Add your own dataset files locally as needed for training and testing.
