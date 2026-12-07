# AGnews Streamlit + Docker deployment patch

This patch is adapted to the project files you uploaded.

## 1. Copy files into your existing project

Copy:
- `app.py` to the `AGnews/` project root
- `Dockerfile` to the `AGnews/` project root
- `.dockerignore` to the `AGnews/` project root
- `requirements-docker.txt` can be used to update your existing `requirements.txt` (merge dependencies rather than blindly replacing your file)

Keep your existing:
- `src/preprocessing.py`
- `src/sequence_utils.py`
- `models/simple_rnn_model.keras`

## 2. Export the missing assets

Your training notebook saves the model, but it does not currently save the fitted `SimpleTokenizer` or the `LabelEncoder` class order.

Open `notebooks/03_rnn_classification.ipynb`, run all cells, then add and run the contents of `EXPORT_ASSETS.py.txt` at the end.

You should then have:
- `models/simple_rnn_model.keras`
- `models/tokenizer.json`
- `models/label_names.json`

The app uses the same `preprocess(..., use_stopwords=True, mode="lemma")`, `SimpleTokenizer`, and post-padding/truncation with `MAX_LEN = 40` as the uploaded RNN notebook's setup.

IMPORTANT: this assumes the `clean_text` column in your processed CSV files was generated with those same preprocessing options. If it was generated differently, change the app preprocessing to match the original data-preparation step exactly.

## 3. Run locally from the project root

```bash
pip install -r requirements-docker.txt
streamlit run app.py
```

Open the local URL printed by Streamlit (normally http://localhost:8501).

## 4. Build and run Docker

Run these commands from the `AGnews/` project root:

```bash
docker build -t agnews-classifier .
docker run --rm -p 8501:8501 agnews-classifier
```

Then open http://localhost:8501.

The Docker image expects the three files listed above to exist in `models/` before building.
