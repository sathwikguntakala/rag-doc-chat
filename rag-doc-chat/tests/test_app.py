from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app.py")


def test_app_loads_and_answers_from_sample_doc():
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    # choose offline settings, load sample, ask a question
    at.sidebar.selectbox[0].set_value("tfidf")   # embeddings
    at.sidebar.selectbox[1].set_value("none")    # LLM
    at.run()
    next(b for b in at.sidebar.button if b.label == "Load sample document").click().run()
    assert not at.exception
    at.chat_input[0].set_value("What is data leakage?").run()
    assert not at.exception
    assistant = [m for m in at.chat_message if m.name == "assistant"]
    assert assistant and "retrieval only" in assistant[-1].markdown[0].value
