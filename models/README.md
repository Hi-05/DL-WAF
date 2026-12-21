# Models Directory

Binary model weights are intentionally excluded via `.gitignore` (see root `.gitignore`) and stored in Google Drive (`MyDrive/DL-WAF/models/`).

## Phase 1 Artifacts (Deduplicated CSIC-2010)
- `baseline_tfidf.pkl` — Fitted character n-gram TF-IDF vectorizer (2–4 grams, 5,000 features)
- `baseline_dt.pkl` — Decision Tree baseline (F1: 95.86%, FPR: 6.53%, CPU: 2.218 ms/req)
- `baseline_rf.pkl` — Random Forest baseline (F1: 96.99%, FPR: 2.49%, CPU: 57.740 ms/req)
- `char_bilstm_csic.pt` — Char-BiLSTM with Attention & Max Pooling, 699,651 params (F1: 99.72%, FPR: 0.31%, CPU: 11.075 ms/req)
- `distilbert_csic/` — Fine-tuned DistilBERT benchmark, 66,955,010 params (F1: 98.66%, FPR: 0.31%, CPU: 105.101 ms/req)

## Tracked Files
- `char_vocab.json` — Character-to-index vocabulary used by `Char-BiLSTM-Attention` during training and live inference
