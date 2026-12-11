"""Render a self-contained report for local files and GitHub Pages."""

import json
import os
import re
from base64 import b64encode
from pathlib import Path
from stat import S_IMODE
from tempfile import NamedTemporaryFile


WEB = Path(__file__).resolve().parent / "web"
PLACEHOLDER = re.compile(r"<!-- (DASHBOARD_(?:STYLE|DATA|SCRIPT|FAVICON)) -->")


def render_dashboard(snapshot):
    assets = {
        "DASHBOARD_FAVICON": b64encode((WEB / "favicon.png").read_bytes()).decode("ascii"),
        "DASHBOARD_STYLE": (WEB / "dashboard.css").read_text(encoding="utf-8"),
        "DASHBOARD_DATA": json.dumps(
            snapshot, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        ).replace("<", "\\u003c"),
        "DASHBOARD_SCRIPT": (WEB / "dashboard.js").read_text(encoding="utf-8"),
    }
    template = (WEB / "index.html").read_text(encoding="utf-8")
    return PLACEHOLDER.sub(lambda match: assets[match[1]], template)


def write_dashboard(path, snapshot):
    path = Path(path)
    html = render_dashboard(snapshot)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        mode = S_IMODE(path.stat().st_mode)
    except FileNotFoundError:
        mode = 0o644
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as temporary:
        try:
            temporary.write(html)
            temporary.close()
            os.chmod(temporary.name, mode)
            os.replace(temporary.name, path)
        finally:
            Path(temporary.name).unlink(missing_ok=True)
