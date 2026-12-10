# ATLAS: Adaptive Trade & Listing Analysis System

An end-to-end product intelligence project built on Amazon Canada listings. It covers data cleaning, NLP, image classification, demand forecasting, recommendations, a RAG shopping assistant, a REST API and a dashboard.

> **Project status:** a learning and portfolio prototype. Some parts use simulated data. See [Limitations](#limitations) before relying on any result.

## Features

| Module | What it does | Built with |
|---|---|---|
| Data pipeline | Cleans and combines listings and news, engineers features | pandas, NewsAPI, pytrends |
| NLP | Sentiment, category and brand tagging, review and risk scoring | NLTK VADER, keyword rules |
| Computer vision | Classifies product images into 14 categories | ResNet50 (PyTorch) |
| Demand forecasting | 7-day forecast, LSTM vs GRU | PyTorch |
| Recommendations | Hybrid collaborative, content and quality scoring | scikit-learn |
| Shopping assistant | Answers questions from retrieved products | ChromaDB, Sentence Transformers, Gemini |
| API | Search, recommendations, sentiment, fake review check and more | FastAPI |
| Dashboard | Interactive view of the results | Streamlit, Plotly |

## How it works

```
Raw CSVs + news
      |
Phase 1: clean and engineer features   (300,090 records)
      |
Phase 2: NLP                           (50,000 records)
      |
      +-- Phase 3: image download and CNN   (7,325 images)
      +-- Phase 4: demand forecasting       (simulated series)
      +-- Phase 5: recommender              (10,000 products)
      +-- Phase 6: RAG assistant            (5,000 products)
      |
Phase 7: FastAPI  -->  Streamlit dashboard
```

## Project structure

```
├── pipeline/
│   ├── phase1_data_pipeline.py     # Data cleaning and features
│   ├── atlas_phase2.py             # NLP
│   ├── atlas_phase3_download.py    # Image downloader
│   ├── atlas_phase4.py             # Demand forecasting
│   ├── atlas_phase5.py             # Recommender
│   ├── atlas_phase6.py             # RAG assistant
│   └── atlas_phase7.py             # FastAPI service
├── dashboard/
│   ├── streamlit_app.py            # Main dashboard
│   └── atlas_dashboard.html        # Static HTML version
├── data/
│   ├── processed/                  # Processed datasets and summaries
│   └── images/                     # Product images by category
├── models/                         # Saved weights, vectors and results
├── check_data.py                   # Prints dataset statistics
└── requirements.txt
```

## Quick start

The dashboard runs on the processed data included in the repository.

```bash
git clone https://github.com/Rajshreesingh2/ATLAS-Adaptive-Trade-Listing-Analysis-System.git
cd ATLAS-Adaptive-Trade-Listing-Analysis-System

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt
streamlit run dashboard/streamlit_app.py
```

## Running the API

The API and models need packages that are not yet listed in `requirements.txt`:

```bash
pip install fastapi uvicorn torch chromadb sentence-transformers google-generativeai
uvicorn pipeline.atlas_phase7:app --reload --port 8000
```

Interactive docs: http://localhost:8000/docs

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Component status |
| GET | `/stats` | Dataset and model statistics |
| POST | `/products/search` | Semantic search, with keyword fallback |
| GET | `/products/{product_idx}` | Product details |
| POST | `/recommend` | Recommendations |
| POST | `/sentiment` | Sentiment of a text |
| POST | `/fake-review` | Rule-based suspicious review score |
| GET | `/demand/{category}` | Demand forecast (simulated) |
| POST | `/ask` | Shopping assistant |

For semantic search and the assistant, first build the vector store with `python pipeline/atlas_phase6.py`. Gemini answers need your own API key, currently set in `atlas_phase6.py` and `atlas_phase7.py`.

## Rebuilding from raw data

Raw data is not included. Place these files in `data/raw/`:

- `amz_ca_total_products_data_processed.csv` (Amazon Canada products, required)
- `flipkart_drone.csv` (optional)
- `7817_1.csv` (Amazon product reviews, optional)

```bash
pip install pytrends newsapi-python Pillow
python pipeline/phase1_data_pipeline.py
python pipeline/atlas_phase2.py
python pipeline/atlas_phase3_download.py
python pipeline/atlas_phase4.py
python pipeline/atlas_phase5.py
python pipeline/atlas_phase6.py
```

## Results

**NLP (50,000 products)**

| Metric | Value |
|---|---|
| Positive / Neutral / Negative | 34.8% / 51.9% / 13.3% |
| Low / Medium / High risk | 43,938 / 5,992 / 70 |

**Image classification (ResNet50, 14 classes, 1,099 test images)**

| Metric | Value |
|---|---|
| Test accuracy | 44.9% |
| Macro F1 | 0.42 |
| Best class | Kitchen (F1 0.77) |
| Weakest class | Audio (F1 0.00) |

The CNN training notebook is not included in this repository.

**Demand forecasting (25 test samples, scaled data)**

| Model | MAE | RMSE | Directional accuracy |
|---|---|---|---|
| GRU | 0.146 | 0.177 | 60% |
| LSTM | 0.213 | 0.252 | 40% |
| Naive baseline | 0.170 | 0.205 | n/a |

## Limitations

- **Demand data is simulated.** The series is generated from trend, seasonality and noise. The `/demand` endpoint also returns simulated values and does not run the trained GRU.
- **Sentiment is based on product titles.** None of the 50,000 processed records has review text, so these figures do not reflect customer opinion.
- **Fake review detection is rule-based** and has not been validated on labelled data.
- **Brand and category tags use keyword matching**, which causes false matches (for example, "acer" inside "spacer").
- **The recommender is not yet validated.** User interactions are simulated, and the saved Precision@10 and Recall@10 are 0 because the evaluation excludes the items it counts as relevant.
- **Some dashboard values are hardcoded**, and its Market Signals headlines are static samples.

## Future work

- Train forecasting on real sales data and serve the trained model
- Run sentiment and fake review detection on real review text
- Fix recommender evaluation with a train/test split
- Move API keys to environment variables
- Complete `requirements.txt` and add Docker support

## Author

**Rajshree Singh**, B.Tech Computer Science
GitHub: [@Rajshreesingh2](https://github.com/Rajshreesingh2)
