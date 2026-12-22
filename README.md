# Movie Review Sentiment Analysis

Final project for **Python Advanced AI Libraries** (NLP case).

A web app that reads an English movie review and predicts whether it is
**Positive** or **Negative**, with a confidence score and an explanation of
which words drove the prediction.

- **Dataset:** [IMDb Movie Reviews](https://huggingface.co/datasets/stanfordnlp/imdb)
  (Stanford, via Hugging Face Datasets): 25,000 training and 25,000 test reviews, balanced.
- **Model:** scikit-learn `Pipeline`: text cleaning → TF-IDF (10,000 features) →
  Logistic Regression, with `C` tuned by 3-fold cross-validation (`GridSearchCV`).
- **App:** Streamlit. It loads the saved pipeline and never retrains it.

**Screen recording:** https://youtu.be/NAXWrhgq51o

## Results (test set, 25,000 reviews)

| Metric    | Score |
|-----------|-------|
| Accuracy  | 0.883 |
| Precision | 0.88  |
| Recall    | 0.88  |
| F1 score  | 0.88  |

Logistic Regression was compared with Multinomial Naive Bayes on the validation
set (0.890 vs 0.854 accuracy) and kept as the final model. See
`notebooks/02_model_development.ipynb` for the full evaluation and the confusion matrix.

## Project structure

```
movie-sentiment-analysis/
├── app.py                          # Streamlit app
├── preprocessing.py                # Text cleaning, shared by the notebooks and the app
├── models/
│   ├── sentiment_model.pkl         # Full trained pipeline (cleaning + TF-IDF + classifier)
│   └── tfidf_vectorizer.pkl        # The fitted TF-IDF step on its own (also inside the pipeline)
├── notebooks/
│   ├── 01_data_exploration.ipynb   # Loading, cleaning and exploring the data
│   └── 02_model_development.ipynb  # Split, training, tuning, evaluation, saving the model
├── screenshots/                    # App screenshots used in the report
├── requirements.txt
├── report.pdf
└── presentation.pptx
```

## Installation

You need Python 3.12 or later.

1. Clone the repository and go into the project folder:

   ```bash
   git clone https://github.com/IrigoyenCodes/movie-sentiment-analysis.git
   cd movie-sentiment-analysis
   ```

2. Create and activate a virtual environment:

   ```bash
   python -m venv .venv
   source .venv/bin/activate          # macOS / Linux
   source .venv/Scripts/activate      # Windows, Git Bash
   .venv\Scripts\activate             # Windows, PowerShell or cmd
   ```

3. Install the dependencies:

   ```bash
   pip install -r requirements.txt
   ```

## Running the app

```bash
streamlit run app.py
```

The app opens at <http://localhost:8501>. Run the command from the project folder:
the saved pipeline refers to `preprocessing.py`, which must sit next to `app.py`.

### How to use it

1. Type or paste a movie review, or click one of the example buttons.
2. Click **Predict sentiment**.
3. The app shows:
   - the predicted sentiment and its confidence
   - the probability of each class
   - the review with each word highlighted green (pushes towards Positive) or
     red (pushes towards Negative), and a chart of the most influential words
   - optionally, a LIME explanation (tick **Also compute a LIME explanation** in the sidebar)

## Explainability

The app gives two explanations:

- **Word contributions.** For Logistic Regression, the score of a review is
  `intercept + Σ (TF-IDF weight of word × coefficient of word)`, so each term in
  that sum is exactly how much one word moved the prediction. These are the
  highlighted words and the main bar chart.
- **LIME.** LIME removes words at random, watches how the predicted probability
  changes, and fits a simple local model to estimate each word's effect. It is
  model-agnostic, so it works as a cross-check of the first explanation.

## Re-training the model (optional)

The app does not need this. To rebuild `models/sentiment_model.pkl`, run
`notebooks/02_model_development.ipynb` from top to bottom. It downloads the
dataset from Hugging Face, so it needs an internet connection.

```bash
jupyter notebook notebooks/02_model_development.ipynb
```

## Limitations

- TF-IDF treats words independently, so it misses negation and context
  ("not good" counts "good" as positive) and sarcasm.
- The vocabulary is limited to the 10,000 most frequent training words; unknown
  words are ignored.
- The model is trained on English movie reviews only and may not transfer to other domains.

## Authors

- **Aslı Zeynep Akhan** ([@zeynepakhan0](https://github.com/zeynepakhan0)): data exploration
  and model development notebooks, text preprocessing, training, tuning, evaluation
  and the saved model (`notebooks/`, `preprocessing.py`, `models/`)
- Santiago Irigoyen ([@IrigoyenCodes](https://github.com/IrigoyenCodes))
