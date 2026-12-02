import pandas as pd
import streamlit as st
import core

st.set_page_config(
    page_title="MyTravelHelper",
    page_icon="🧳",
    layout="wide",
)

SENTIMENT_ICON = {
    "positive": "😊",
    "neutral": "😐",
    "negative": "😞",
}

ENTITY_COLOR = {
    "LOC": "#1f77b4",
    "TIME": "#2ca02c",
    "PER": "#9467bd",
    "ORG": "#ff7f0e",
    "MISC": "#7f7f7f",
}

SAMPLE_REVIEWS = {
    "Mixed hotel review": (
        "The hotel room was spacious and very clean, but the food was awful and "
        "everything was too expensive. The staff were very friendly and helpful."
    ),
    "Positive trip review": (
        "Amazing stay in Da Nang! The beach location was unbeatable, rooms were spotless, "
        "and the local seafood was delicious at a very reasonable price."
    ),
    "Negative transit review": (
        "Terrible experience. The airport shuttle was two hours late, the room smelled bad, "
        "and customer service ignored our complaints."
    ),
}

SAMPLE_REQUESTS = [
    "Find me a hotel in Paris for tomorrow at 7pm",
    "Book a tour in Kyoto next Friday for 3 days",
    "How do I get from Hanoi to Da Nang on June 5th?",
    "Recommend a good seafood restaurant near Ben Thanh Market tonight",
]


@st.cache_resource(show_spinner=False)
def preload_review_models():
    core.get_sentiment()
    core.get_zeroshot()
    return True


@st.cache_resource(show_spinner=False)
def preload_request_models():
    core.get_zeroshot()
    core.get_ner()
    return True


with st.sidebar:
    st.header("⚙️ Settings & Models")
    aspect_threshold = st.slider(
        "Aspect detection threshold",
        min_value=0.30,
        max_value=0.90,
        value=0.65,
        step=0.05,
        help="Minimum zero-shot confidence to attach an aspect to a clause.",
    )
    topic_threshold = st.slider(
        "Topic detection threshold",
        min_value=0.30,
        max_value=0.90,
        value=0.60,
        step=0.05,
        help="Minimum multi-label confidence to display a topic.",
    )
    st.divider()
    st.subheader("Local HF Models (CPU)")
    st.markdown(
        f"- **Sentiment**: `{core.SENTIMENT_MODEL}`\n"
        f"- **Zero-Shot**: `{core.ZEROSHOT_MODEL}`\n"
        f"- **NER**: `{core.NER_MODEL}`"
    )
    st.caption("100% free local inference via `transformers` (no API key or paid credits).")

st.title("🧳 MyTravelHelper")
st.caption(
    "Travel assistant powered by free Hugging Face models running locally on CPU "
    "(Sentiment, Aspect-Based Sentiment, Topic Detection, Intent & Entity Extraction)."
)

tab1, tab2 = st.tabs(["📝 Review Analysis", "💬 Request Understanding"])

with tab1:
    st.markdown("**Quick sample reviews:**")
    sample_cols = st.columns(len(SAMPLE_REVIEWS))
    for col, (label, sample_text) in zip(sample_cols, SAMPLE_REVIEWS.items()):
        if col.button(label, width="stretch"):
            st.session_state["review_input"] = sample_text

    review = st.text_area(
        "Enter a travel review (English)",
        height=140,
        key="review_input",
        placeholder="The hotel room was spacious but the food was bad and pricey.",
    )

    if st.button("Analyze review", type="primary") and review.strip():
        with st.spinner("Running local Hugging Face models (first run downloads & caches them)..."):
            preload_review_models()
            sentiment = core.analyze_sentiment(review)
            aspects = core.aspect_sentiment(review, threshold=aspect_threshold)
            topics = core.detect_topics(review, threshold=topic_threshold)

        col_sent, col_topics = st.columns([1, 1])

        with col_sent:
            icon = SENTIMENT_ICON.get(sentiment["label"], "")
            st.subheader("Overall Sentiment")
            st.metric(
                label="Predicted polarity",
                value=f"{icon} {sentiment['label'].capitalize()}",
                delta=f"Confidence: {sentiment['score']:.1%}",
            )
            score_df = pd.DataFrame(
                {
                    "Sentiment": ["positive", "neutral", "negative"],
                    "Score": [
                        sentiment["all_scores"].get("positive", 0.0),
                        sentiment["all_scores"].get("neutral", 0.0),
                        sentiment["all_scores"].get("negative", 0.0),
                    ],
                }
            ).set_index("Sentiment")
            st.bar_chart(score_df, height=180)

        with col_topics:
            st.subheader("Detected Topics")
            if topics:
                for topic_name, topic_score in topics:
                    st.write(f"**{topic_name.capitalize()}** — `{topic_score:.1%}`")
                    st.progress(min(max(topic_score, 0.0), 1.0))
            else:
                st.info("No topics exceeded the current threshold.")

        st.divider()
        st.subheader("Aspect-Based Sentiment")
        if aspects:
            aspect_cols = st.columns(min(len(aspects), 3))
            for idx, (aspect_name, info) in enumerate(aspects.items()):
                a_icon = SENTIMENT_ICON.get(info["label"], "")
                with aspect_cols[idx % len(aspect_cols)]:
                    with st.container(border=True):
                        st.markdown(
                            f"### {a_icon} {aspect_name.capitalize()}\n"
                            f"**Sentiment:** `{info['label']}` ({info['score']:.0%})  \n"
                            f"**Relevance:** `{info['aspect_score']:.0%}`"
                        )
                        for clause in info["sentences"]:
                            st.caption(f'“{clause}”')
        else:
            st.info("No clear aspect found. Try lowering the aspect threshold in the sidebar.")

with tab2:
    st.markdown("**Quick sample requests:**")
    req_cols = st.columns(2)
    for idx, sample_req in enumerate(SAMPLE_REQUESTS):
        if req_cols[idx % 2].button(sample_req, width="stretch", key=f"sample_req_{idx}"):
            st.session_state["request_input"] = sample_req

    req = st.text_input(
        "Enter a travel request (English)",
        key="request_input",
        placeholder="Find me a hotel in Paris for tomorrow at 7pm",
    )

    if st.button("Understand request", type="primary") and req.strip():
        with st.spinner("Running local intent & entity models..."):
            preload_request_models()
            res = core.understand_request(req)

        col_intent, col_ent = st.columns([1, 1])

        with col_intent:
            st.subheader("Predicted Intent")
            st.metric(
                label="Primary intent",
                value=res["intent"],
                delta=f"Confidence: {res['score']:.1%}",
            )
            st.markdown("**Top-3 candidate intents:**")
            for cand_intent, cand_score in res["top_intents"]:
                st.write(f"- **{cand_intent}** (`{cand_score:.1%}`)")
                st.progress(min(max(cand_score, 0.0), 1.0))

        with col_ent:
            st.subheader("Extracted Entities")
            if res["entities"]:
                badges = " ".join(
                    f'<span style="background:{ENTITY_COLOR.get(e["type"], "#555")};'
                    f'color:white;padding:3px 8px;border-radius:12px;margin-right:6px;'
                    f'font-size:0.85rem;"><b>{e["type"]}</b>: {e["text"]}</span>'
                    for e in res["entities"]
                )
                st.markdown(badges, unsafe_allow_html=True)
                st.write("")
                st.dataframe(
                    pd.DataFrame(res["entities"]),
                    width="stretch",
                    hide_index=True,
                )
            else:
                st.info("No named entities or time expressions detected.")
