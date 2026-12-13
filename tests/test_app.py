from pathlib import Path

from streamlit.testing.v1 import AppTest

from tests.conftest import requires_model


@requires_model
def test_streamlit_demo_runs_sample_prediction():
    at = AppTest.from_file(
        str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"), default_timeout=60
    ).run()
    assert not at.exception
    at.button[0].click().run()
    assert not at.exception
    values = {m.label: m.value for m in at.metric}
    assert values["Exercise"] in {"BENCH", "DEAD", "OHP", "ROW", "SQUAT", "REST"}
