import streamlit as st
import joblib
import pandas as pd
from pypdf import PdfReader

st.set_page_config(page_title="News Category Predictor", page_icon="📰", layout="wide")
st.markdown("""
<style>
.stApp {background:linear-gradient(135deg,#e0ecff 0%,#f6f8fb 50%,#f1e8ff 100%); background-attachment:fixed;}
[data-testid="stHeader"] {background:transparent;}
[data-testid="stSidebar"] {background:#eff5ff;}
[data-testid="stVerticalBlockBorderWrapper"], .st-key-card {background:#fff; border-radius:18px;}
.st-key-card {padding:24px;}
textarea {background:#f8f8f6 !important;}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    return joblib.load("news_model.pkl")


tfidf, model, le = load_model()

with st.sidebar:
    st.header("📰 News Insight")
    st.caption("AI-Powered News Article Analysis")
    st.divider()
    st.subheader("🎯 About This Project")
    st.write("This application uses TF-IDF and a Logistic Regression model "
             "to predict the category of a news article.")
    st.divider()
    st.subheader("📊 Features")
    st.markdown("- Machine Learning prediction\n- PDF upload\n- Text input\n"
                "- Confidence scores\n- Important words\n- History and feedback")
    st.divider()
    top_n = st.slider("Important words to show", 5, 20, 10)
    min_conf = st.slider("Low confidence warning (%)", 30, 90, 60)

st.title("📰 News Category Predictor")
st.write("Upload a PDF or enter a news article to find its category.")
st.divider()
st.header("📝 Enter Your Article Details")
st.caption("Use either option. If a PDF is uploaded, it is used instead of the text.")

state = st.session_state
state.setdefault("history", [])
state.setdefault("typed", "")

examples = {
    "Business": "The company reported higher profits and its shares rose",
    "Entertainment": "The actor won an award for best film",
    "Politics": "The minister announced a new election policy",
    "Sport": "The team won the final match by two goals",
    "Tech": "The new smartphone software improves internet security",
}


def use_example():
    if state.example:
        state.typed = examples[state.example]


def clear():
    state.typed = ""
    state.example = None
    state.pop("result", None)
    state.upload_id = state.get("upload_id", 0) + 1


with st.container(border=True, key="card"):
    st.selectbox("Try an example", list(examples), index=None,
                 key="example", on_change=use_example)
    left, right = st.columns(2)
    with left:
        st.subheader("📄 PDF Upload")
        file = st.file_uploader("Upload a whole PDF", type="pdf",
                                key=f"pdf{state.get('upload_id', 0)}")
    with right:
        st.subheader("⌨️ Text Entry")
        typed = st.text_area("News text", key="typed", height=160)
    a, b = st.columns([4, 1])
    clicked = a.button("🔍 Predict Category", type="primary", use_container_width=True)
    b.button("Clear", on_click=clear, use_container_width=True)

if clicked:
    state.pop("result", None)
    text = typed
    if file:
        try:
            text = " ".join(p.extract_text() or "" for p in PdfReader(file).pages)
        except Exception:
            text = ""
            st.error("This PDF could not be read. It may be damaged or password protected.")
    if tfidf.transform([text]).nnz == 0:
        st.warning("No readable English words found. Add text or choose another PDF.")
    else:
        state.result = text
        probs = model.predict_proba(tfidf.transform([text]))[0]
        state.history.append({"Category": str(le.classes_[probs.argmax()]).title(),
                              "Confidence": f"{probs.max():.1%}",
                              "Preview": text[:60], "Feedback": ""})
        st.toast("Prediction ready", icon="✅")
        if probs.max() >= 0.8:
            st.balloons()

if "result" in state:
    text = state.result
    X = tfidf.transform([text])
    probs = model.predict_proba(X)[0]
    best = probs.argmax()
    names = [str(n).title() for n in le.classes_]

    st.header("📈 Prediction Result")
    a, b, c = st.columns(3)
    a.metric("Category", names[best])
    b.metric("Confidence", f"{probs[best]:.1%}")
    c.metric("Words read", f"{len(text.split()):,}")
    if probs[best] * 100 < min_conf:
        st.warning("The model is unsure. Try a longer article and check the other categories.")
    else:
        st.success(f"This article looks like {names[best]} news.")

    st.subheader("🧠 Feedback on this prediction")
    icons = {"Business": "💼", "Entertainment": "🎬", "Politics": "🏛️",
             "Sport": "🏆", "Tech": "💻"}
    order = probs.argsort()[::-1]
    second = order[1]
    vocab = tfidf.get_feature_names_out()
    weights = X.toarray()[0] * model.coef_[best]
    key_words = [vocab[i] for i in weights.argsort()[::-1][:3] if weights[i] > 0]
    count = len(text.split())

    with st.container(border=True):
        st.markdown(f"### {icons.get(names[best], '📰')} {names[best]}")
        st.progress(float(probs[best]), text=f"Confidence {probs[best]:.1%}")
        if key_words:
            st.write("**Why:** words such as " + ", ".join(key_words)
                     + " pushed the result towards this category.")
        st.write(f"**Next closest:** {names[second]} ({probs[second]:.1%})")
        if count < 30:
            st.info("Tip: this text is short. Paste a full article for a more reliable result.")
        elif probs[best] - probs[second] < 0.2:
            st.info("Tip: two categories are close. This article may cover both topics.")
        else:
            st.info("The result is clearly ahead of the other categories.")

    one, two = st.tabs(["All categories", "Important words"])
    one.bar_chart(pd.Series(probs, index=names))
    words = pd.Series(X.toarray()[0] * model.coef_[best],
                      index=tfidf.get_feature_names_out())
    top = words[words > 0].nlargest(top_n)
    if top.empty:
        two.write("No strong words found.")
    else:
        two.bar_chart(top)

    st.header("💬 Your Feedback")
    with st.form("feedback", clear_on_submit=True):
        correct = st.radio("Was the prediction correct?", ["Yes", "No"], horizontal=True)
        actual = st.selectbox("If not, what is the right category?", names, index=int(best))
        rating = st.slider("Rate this app", 1, 5, 4)
        comment = st.text_input("Comment (optional)")
        if st.form_submit_button("Send feedback"):
            right_label = names[best] if correct == "Yes" else actual
            state.history[-1]["Feedback"] = f"{right_label}, {rating}/5 {comment}"
            st.success("Thank you. Your feedback was added to the history.")

if state.history:
    st.header("🕘 History")
    table = pd.DataFrame(state.history)
    st.dataframe(table, use_container_width=True, hide_index=True)
    st.download_button("Download history and feedback", table.to_csv(index=False),
                       "history.csv")
