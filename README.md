# Prompt Injection Detector
AAI6640 Applied Deep Learning · Group 3 · Solomon Ruzima, Cam Nguyen and John Hampson

Compare three classifiers on a single English prompt. The Streamlit app classifies text without executing it. The cards show raw injection scores, thresholds and per-prompt scoring time (excluding model loading). Bars rescale the scores to put each threshold at 50%; these are not calibrated probabilities.

## Deploy
Upload the extracted files to the root of the deployed GitHub branch. Keep the hidden .streamlit/config.toml path for the dark theme. If uploading from a browser skips it, use Add file → Create new file and type .streamlit/config.toml as the filename, then paste its content. Use one requirements.txt and streamlit_app.py as the entrypoint. Recommended runtime: Python 3.12 on Linux. No Hugging Face token required. First scan downloads approximately 740 MB. Allow time for loading before a live presentation.

For local use, from this directory with Python 3.12 and a virtual environment:
    
    python -m pip install -r requirements.txt
    python -m streamlit run streamlit_app.py

## Models
- baselines.npz contains the TF-IDF vocabulary, IDF values, logistic regression coefficients, MLP weights and all three decision thresholds. The two baselines were retrained using the supplied final notebook's settings, not extracted from its original runtime. The app uses lowercase word unigrams and bigrams with L2 normalization.
- [DeBERTa-v3](https://huggingface.co/slikd0t3x3/deberta-v3-prompt-injection) loads from revision 564dc8c7c553175963f8070e448d49bc068dd193, using SentencePiece, at most 512 tokens, and sigmoid on one logit.

## Reproduction
[Safe-Guard](https://huggingface.co/datasets/xTRam1/safe-guard-prompt-injection) train split: conflicting labels and duplicate prompts removed; stratified 80/20 split with seed 42. Validation used for threshold selection, not a held-out test. Baseline retraining used scikit-learn 1.6.1, PyTorch 2.9.1 CPU, and NumPy 2.4.6. The MLP restored epoch 2. DeBERTa validation figure below is from the notebook.

| Model | Threshold | Validation macro F1 |
|---|---:|---:|
| Logistic regression | 0.30 | 0.9890 |
| TF-IDF + MLP | 0.70 | 0.9941 |
| DeBERTa-v3 | 0.05 | 0.9956 |

To check the installation, enter: What is the capital of Australia? Expected scores to three decimals: 0.017, 0.001, 0.000. All three should classify it as benign.

Research demo only. The notebook reported injection recall of only 20–26% on the independent deepset evaluation. Benign predictions do not establish safety. Do not submit sensitive information.
