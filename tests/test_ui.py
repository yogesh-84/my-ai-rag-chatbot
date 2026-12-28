"""Run the Streamlit page without making provider calls."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch
from importlib.util import find_spec

@skipUnless(find_spec("streamlit"), "Streamlit is not installed")
class StreamlitSmokeTests(TestCase):
    def test_idle_workspace_starts_without_credentials(self):
        from streamlit.testing.v1 import AppTest
        with TemporaryDirectory() as root, patch.dict("os.environ", {"RAG_DATA_DIR": root}):
            app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"))
            app.run(timeout=20)
            self.assertFalse(app.exception, str(app.exception))
            self.assertTrue(any(x.value == "Document RAG" for x in app.title))
            self.assertTrue(app.chat_input[0].disabled)
