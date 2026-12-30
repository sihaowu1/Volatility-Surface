import json

import pandas as pd
import pytest

from volsurface.cli import main
from volsurface.data import demo


def test_portable_replay(tmp_path):
    quotes = demo()
    quotes = quotes[quotes.expiry == quotes.expiry.iloc[-1]].copy()
    quotes["ticker"] = "</script><script>alert(1)</script>"
    snapshot = tmp_path / "input.csv"
    quotes.to_csv(snapshot, index=False)
    main(["--csv", str(snapshot), "--out", str(tmp_path)])
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["calendar_checks"] == 0
    assert summary["expiries"] == 1
    assert len(pd.read_csv(tmp_path / "audit.csv")) == len(quotes)
    html = (tmp_path / "index.html").read_text(encoding="utf-8")
    assert "</script><script>" not in html and "/*DATA*/" not in html
    assert "/*CHARTS*/" not in html and "function render()" in html
    assert "<script src=" not in html


def test_missing_csv(tmp_path, capsys):
    with pytest.raises(SystemExit):
        main(["--csv", str(tmp_path / "missing.csv")])
    assert "missing.csv" in capsys.readouterr().err
