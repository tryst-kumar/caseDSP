# Streamlit Deployment for Digits kNN

This repository now includes a Streamlit app that trains a kNN digit classifier on an input image formatted as 50x100 blocks (like the original `digits1.png` input).

## Files

- `streamlit_app.py` - main Streamlit app.
- `requirements.txt` - Python package dependencies for Streamlit deploy.
- `.streamlit/config.toml` - Streamlit runtime config.
- `app.py` - original script preserved.

## Run locally

1. Create and activate a virtual environment:

```bash
python -m venv venv
source venv/bin/activate
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Start Streamlit:

```bash
streamlit run streamlit_app.py
```

4. Upload `digits1.png` in the web UI.

## Deploy to Streamlit Cloud

1. Push repository to GitHub.
2. In Streamlit Cloud, create a new app and point to `streamlit_app.py`.
3. Use defaults; if required, specify `python_version` as `3.11` or `3.12`.

## Notes

- `opencv-python` replaces direct `cv2` package reference.
- If the image has different dimensions, adapt the 50x100 block logic accordingly.
