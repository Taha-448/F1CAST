"""Offline integration check. No API calls, real state changes or email."""
import json
import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

os.environ["MPLBACKEND"] = "Agg"
root = Path(__file__).resolve().parent
sys.path.insert(0, str(root / "scripts"))
import pandas as pd
from engineer import build_features
from main import run_pipeline
import notifier
import state


def check():
    build_features(root / "data/raw/pro_f1_raw.parquet")
    df = pd.read_parquet("data/engineered/pro_f1_engineered.parquet")
    teams = df.groupby(["Season", "Round", "Team"])
    assert teams[["TeamForm", "Team_DNF_Rate"]].nunique().max().max() == 1
    path = Path(run_pipeline(forecast=True)["last_pred_json"])
    original = path.read_bytes()
    assert not list(Path("comparisons").glob("*.json"))
    data = json.loads(original)
    report = json.loads(Path(run_pipeline()["last_comp_json"]).read_text())
    assert path.read_bytes() == original and report["source"] == "archived"
    args = data["season"], data["round"], data["gp_name"]
    prediction = notifier.format_prediction_email(*args, data["predictions"])
    comparison = notifier.format_comparison_email(*args, report["comparison"], report["spearman_correlation"])
    with patch.dict(os.environ, RESEND_API_KEY="test"), patch("urllib.request.urlopen") as send:
        send.return_value.__enter__.return_value.read.return_value = b'{"id":"test"}'
        for html in (prediction, comparison):
            assert notifier.send_email("test", html, "test@example.org")
        assert send.call_count == 2
    state.mark_prediction_sent(*args[:2], state_file="state.json")
    assert state.is_prediction_sent(*args[:2], state_file="state.json")
    assert not state.is_comparison_sent(*args[:2], state_file="state.json")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        os.chdir(tmp)
        try:
            check()
        finally:
            os.chdir(root)

