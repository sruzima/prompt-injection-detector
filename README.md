# Prompt Injection Detector

A Streamlit demo of [DeBERTa-v3](https://huggingface.co/slikd0t3x3/deberta-v3-prompt-injection) for English prompt classification. The app scores text without executing it. It displays CPU inference time including tokenization and excludes model loading.

## Run locally (Python 3.12)

    python -m pip install -r requirements.txt
    python -m streamlit run app.py

The first scan downloads the public model (about 740 MB). The app caches it for subsequent scans. No API key is required.

## Streamlit Community Cloud

Select this repository, branch main, entrypoint app.py, and Python 3.12. Keep both app.py and requirements.txt in the repository root.

## Interpretation

The model produces one logit. A sigmoid converts it to an injection score. The project validation threshold is 0.05. The app evaluates at most 512 tokens including special tokens. The score is not a guarantee of safety. The class project found that detection dropped substantially on an independent dataset. Use this as a research demonstration only. Avoid submitting sensitive prompts.
