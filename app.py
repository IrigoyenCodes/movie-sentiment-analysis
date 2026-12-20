"""Streamlit app for the Movie Review Sentiment Analysis project.

Loads the trained pipeline saved by notebooks/02_model_development.ipynb
(cleaning -> TF-IDF -> Logistic Regression) and predicts whether a movie
review is Positive or Negative. The model is only loaded, never retrained.

Run with:  streamlit run app.py
"""

import html
import pickle
import re
import sys
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "models" / "sentiment_model.pkl"

# The saved pipeline references preprocessing.clean_reviews, so the folder
# containing preprocessing.py must be importable before unpickling.
sys.path.insert(0, str(APP_DIR))
from preprocessing import clean_text  # noqa: E402

CLASS_NAMES = ["Negative", "Positive"]

# Test-set results reported in notebooks/02_model_development.ipynb
TEST_METRICS = {
    "Accuracy": 0.883,
    "Precision": 0.88,
    "Recall": 0.88,
    "F1 score": 0.88,
}

EXAMPLES = {
    "Positive": (
        "This film was an absolute delight. The acting was excellent, the "
        "story kept me hooked from start to finish and the soundtrack was "
        "wonderful. One of the best movies I have seen this year."
    ),
    "Negative": (
        "What a waste of two hours. The plot made no sense, the dialogue was "
        "awful and I was bored the whole time. Easily the worst movie I have "
        "seen in a long time."
    ),
    "Mixed": (
        "The visuals were great and the lead actor did a good job, but the "
        "story was predictable and the ending felt rushed and disappointing."
    ),
    "Tricky (negation)": (
        "This movie was not good at all. I did not enjoy it and would not "
        "recommend it to anyone."
    ),
}


# --------------------------------------------------------------------------
# Model loading
# --------------------------------------------------------------------------
@st.cache_resource
def load_model():
    with open(MODEL_PATH, "rb") as file:
        return pickle.load(file)


def word_contributions(model, text):
    """Contribution of each word to the Positive score of one review.

    For a linear model the score (log-odds of Positive) is
        intercept + sum_i tfidf_i * coefficient_i
    so tfidf_i * coefficient_i is exactly how much word i pushed the
    prediction towards Positive (> 0) or Negative (< 0).
    """
    tfidf = model.named_steps["tfidf"]
    classifier = model.named_steps["classifier"]

    vector = tfidf.transform([clean_text(text)])
    feature_names = tfidf.get_feature_names_out()
    coefficients = classifier.coef_[0]

    indices = vector.indices
    values = vector.data * coefficients[indices]
    return pd.DataFrame({"Word": feature_names[indices], "Contribution": values})


def highlight_text(text, contributions):
    """Return HTML for the review with each known word coloured by its effect."""
    lookup = dict(zip(contributions["Word"], contributions["Contribution"]))
    max_abs = max((abs(v) for v in lookup.values()), default=0) or 1.0
    # Same token rule as TfidfVectorizer's default token_pattern
    token_pattern = re.compile(r"(?u)\b\w\w+\b")

    parts, last = [], 0
    for match in token_pattern.finditer(text):
        parts.append(html.escape(text[last:match.start()]))
        word = match.group(0)
        value = lookup.get(word.lower())
        if value is None or abs(value) < 1e-9:
            parts.append(html.escape(word))
        else:
            alpha = 0.15 + 0.65 * abs(value) / max_abs
            rgb = "46, 160, 67" if value > 0 else "218, 54, 51"
            parts.append(
                f'<span title="{value:+.3f}" style="background: rgba({rgb}, '
                f'{alpha:.2f}); border-radius: 4px; padding: 0 2px;">'
                f"{html.escape(word)}</span>"
            )
        last = match.end()
    parts.append(html.escape(text[last:]))
    return (
        '<div style="line-height: 1.9; font-size: 1.05rem; padding: 0.8rem 1rem; '
        'border: 1px solid rgba(128,128,128,0.3); border-radius: 8px;">'
        + "".join(parts)
        + "</div>"
    )


def contribution_chart(contributions, top_n):
    top = contributions.reindex(
        contributions["Contribution"].abs().sort_values(ascending=False).index
    ).head(top_n)
    top = top.assign(Effect=np.where(top["Contribution"] > 0, "Positive", "Negative"))
    return (
        alt.Chart(top)
        .mark_bar()
        .encode(
            x=alt.X("Contribution:Q", title="Contribution to Positive score"),
            y=alt.Y("Word:N", sort="-x", title=None, axis=alt.Axis(labelOverlap=False)),
            color=alt.Color(
                "Effect:N",
                scale=alt.Scale(domain=["Positive", "Negative"], range=["#2ea043", "#da3633"]),
                legend=None,
            ),
            tooltip=["Word", alt.Tooltip("Contribution:Q", format="+.3f")],
        )
        .properties(height=alt.Step(24))
    )


def lime_explanation(model, text, num_features, num_samples):
    from lime.lime_text import LimeTextExplainer

    explainer = LimeTextExplainer(class_names=CLASS_NAMES, random_state=42)
    explanation = explainer.explain_instance(
        text,
        lambda texts: model.predict_proba(list(texts)),
        num_features=num_features,
        num_samples=num_samples,
        labels=(1,),
    )
    return pd.DataFrame(explanation.as_list(label=1), columns=["Word", "Contribution"])


# --------------------------------------------------------------------------
# Page
# --------------------------------------------------------------------------
st.set_page_config(page_title="Movie Review Sentiment", page_icon="🎬", layout="wide")

with st.sidebar:
    st.header("About the model")
    st.markdown(
        "- **Dataset:** IMDb movie reviews (Stanford, 50,000 reviews)\n"
        "- **Pipeline:** text cleaning → TF-IDF (10,000 words) → "
        "Logistic Regression (C tuned with GridSearchCV)\n"
        "- **Output:** Positive or Negative, with a confidence score"
    )
    st.subheader("Test-set results")
    st.dataframe(
        pd.DataFrame({"Metric": TEST_METRICS.keys(), "Score": TEST_METRICS.values()}),
        hide_index=True,
        width="stretch",
    )
    st.subheader("Explanation settings")
    top_n = st.slider("Words shown in the chart", 5, 25, 12)
    use_lime = st.checkbox("Also compute a LIME explanation", value=False)
    lime_samples = st.select_slider(
        "LIME samples", options=[500, 1000, 2000, 5000], value=1000, disabled=not use_lime
    )

st.title("🎬 Movie Review Sentiment Analysis")
st.write(
    "Type or paste a movie review in English. The model predicts whether it is "
    "**Positive** or **Negative** and shows which words drove the decision."
)

try:
    model = load_model()
except FileNotFoundError:
    st.error(f"Model file not found: {MODEL_PATH}. Run notebooks/02_model_development.ipynb first.")
    st.stop()

if "review" not in st.session_state:
    st.session_state.review = ""

st.caption("Try an example:")
example_cols = st.columns(len(EXAMPLES))
for col, (name, example) in zip(example_cols, EXAMPLES.items()):
    if col.button(name, width="stretch"):
        st.session_state.review = example

review = st.text_area("Movie review", key="review", height=180,
                      placeholder="e.g. The acting was brilliant but the story dragged on...")

if st.button("Predict sentiment", type="primary"):
    if not review.strip():
        st.warning("Please enter a review first.")
        st.stop()

    probabilities = model.predict_proba([review])[0]
    predicted = int(np.argmax(probabilities))
    confidence = probabilities[predicted]
    contributions = word_contributions(model, review)

    st.divider()
    left, right = st.columns([1, 2])
    with left:
        st.subheader("Prediction")
        emoji = "😊" if predicted == 1 else "😞"
        st.metric("Predicted sentiment", f"{emoji} {CLASS_NAMES[predicted]}")
        st.metric("Confidence", f"{confidence:.1%}")
        if confidence < 0.65 and not contributions.empty:
            st.info("Low confidence: the review contains mixed or few strong sentiment words.")
    with right:
        st.subheader("Class probabilities")
        prob_df = pd.DataFrame({"Sentiment": CLASS_NAMES, "Probability": probabilities})
        st.altair_chart(
            alt.Chart(prob_df)
            .mark_bar()
            .encode(
                x=alt.X("Probability:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
                y=alt.Y("Sentiment:N", title=None),
                color=alt.Color(
                    "Sentiment:N",
                    scale=alt.Scale(domain=CLASS_NAMES, range=["#da3633", "#2ea043"]),
                    legend=None,
                ),
                tooltip=["Sentiment", alt.Tooltip("Probability:Q", format=".1%")],
            )
            .properties(height=120),
            width="stretch",
        )

    st.subheader("Why this prediction?")
    if contributions.empty:
        st.info("None of the words in this review are in the model's vocabulary, "
                "so the prediction only reflects the model's baseline.")
    else:
        st.markdown(
            "Words highlighted in <span style='color:#2ea043'><b>green</b></span> push the "
            "prediction towards Positive, words in <span style='color:#da3633'><b>red</b></span> "
            "towards Negative. Darker means a stronger effect. Hover over a word to see its value.",
            unsafe_allow_html=True,
        )
        st.markdown(highlight_text(review, contributions), unsafe_allow_html=True)
        st.write("")
        st.caption("Each bar is TF-IDF weight × model coefficient: the exact contribution "
                   "of that word to the Logistic Regression score.")
        st.altair_chart(contribution_chart(contributions, top_n), width="stretch")

    if use_lime:
        st.subheader("LIME explanation")
        st.caption("LIME removes words at random, watches how the predicted probability "
                   "changes, and fits a simple model to estimate each word's effect.")
        with st.spinner("Computing LIME explanation..."):
            lime_df = lime_explanation(model, review, top_n, lime_samples)
        st.altair_chart(contribution_chart(lime_df, top_n), width="stretch")
