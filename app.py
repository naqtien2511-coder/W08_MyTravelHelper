"""Streamlit UI"""
import streamlit as st

from nlp_models import (
    analyze_aspects,
    analyze_sentiment,
    classify_intent,
    detect_topics,
    extract_entities,
)

st.set_page_config(page_title="MyTravelHelper", page_icon="🧭", layout="centered")
st.title("🧭 MyTravelHelper")
st.caption("A Vietnamese travel text assistant")
st.info(
    "Welcome to the app! Let's try finding u a new hotel to stay in :)"
)

with st.expander("Models and limitations"):
    st.markdown(
        """
        - **Sentiment:** Vietnamese PhoBERT classifier. Its training data is product reviews, not travel reviews.
        - **Intent and topics:** multilingual MiniLM zero-shot classifier. Candidate labels and their wording affect the scores.
        - **Entities:** Vietnamese NER for general person/location/organization spans; date and budget hints use simple patterns.
        - **Aspect demo:** keyword matching plus sentiment per clause. It is not a dedicated aspect-based sentiment model.
        """
    )

review_tab, request_tab, topic_tab = st.tabs(
    ["Review sentiment", "Travel request", "Review topics"]
)

with review_tab:
    st.subheader("Sentiment and aspects")
    review = st.text_area(
        "Enter a Vietnamese travel review",
        "Khách sạn 3.4 sao, nhân viên thân thiện nhưng giá phòng hơi cao.",
        height=120,
        key="review_input",
    )
    if st.button("Analyze review", type="primary", key="review_button"):
        try:
            with st.spinner("Loading or running local sentiment model…"):
                result = analyze_sentiment(review)
                aspects = analyze_aspects(review)
            st.metric("Overall sentiment", result["label"], f"Score: {result['score']:.3f}")
            st.caption("The score is the model's output score, not a guarantee of correctness.")
            st.write("**Aspect-based demo**")
            if aspects:
                st.dataframe(aspects, use_container_width=True, hide_index=True)
            else:
                st.info("No aspect keywords matched. Try mentioning food, room, service, price, transport, or attractions.")
        except Exception as exc:
            st.error(f"Analysis failed: {exc}")

with request_tab:
    st.subheader("Intent and entities")
    request = st.text_area(
        "Enter a travel request",
        "Tìm khách sạn 5 sao ở Đà Nẵng cuối tuần này, ngân sách khoảng 2.500.000đ một đêm.",
        height=120,
        key="request_input",
    )
    if st.button("Analyze request", type="primary", key="request_button"):
        try:
            with st.spinner("Loading or running local intent and NER models…"):
                intent = classify_intent(request)
                entities = extract_entities(request)
            st.metric("Likely intent", intent["label"], f"Score: {intent['score']:.3f}")
            st.write("**Extracted entities and hints**")
            st.json(entities)
            st.caption("Review the extracted location, date, and budget before using them.")
        except Exception as exc:
            st.error(f"Analysis failed: {exc}")

with topic_tab:
    st.subheader("Topics in a travel review")
    topic_review = st.text_area(
        "Enter a Vietnamese travel review",
        "Bữa sáng ngon, phòng sạch nhưng xe đưa đón sân bay khá đắt.",
        height=120,
        key="topic_input",
    )
    threshold = st.slider("Minimum score to display", 0.10, 0.70, 0.28, 0.02)
    if st.button("Detect topics", type="primary", key="topic_button"):
        try:
            with st.spinner("Loading or running local topic model…"):
                topics = detect_topics(topic_review, threshold)
            if topics:
                st.dataframe(topics, use_container_width=True, hide_index=True)
            else:
                st.warning("No topic passed this threshold. Try lowering it.")
        except Exception as exc:
            st.error(f"Analysis failed: {exc}")

st.divider()
st.caption("Exercise H - Project ID: 25127518")
