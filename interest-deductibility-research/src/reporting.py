"""Plain academic-style HTML report builder (white background, serif text, ruled tables)."""
from __future__ import annotations

import base64
import html
import io
from pathlib import Path

import pandas as pd

CSS = """
body{background:#fff;color:#111;font-family:Georgia,'Times New Roman',serif;max-width:60rem;
margin:2.5rem auto;padding:0 1rem;line-height:1.5;font-size:16px}
h1{font-size:1.6rem;font-weight:normal;border-bottom:1px solid #000;padding-bottom:.3rem}
h2{font-size:1.25rem;font-weight:normal;margin-top:2rem;border-bottom:1px solid #999}
h3{font-size:1.05rem;font-weight:normal;font-style:italic}
table{border-collapse:collapse;margin:1rem 0;font-size:.85rem;font-family:Helvetica,Arial,sans-serif}
th,td{padding:.25rem .6rem;text-align:right;vertical-align:top}
th:first-child,td:first-child{text-align:left}
thead th{border-top:1.5px solid #000;border-bottom:1px solid #000;font-weight:normal}
tbody tr:last-child td{border-bottom:1.5px solid #000}
p.note,caption{font-size:.85rem;color:#333;text-align:left}
.meta{font-size:.85rem;color:#444}
img{max-width:100%;margin:.5rem 0}
code{font-size:.85rem}
.tablewrap{overflow-x:auto}
"""


class Report:
    def __init__(self, title: str, subtitle: str = ""):
        self.parts = [f"<h1>{html.escape(title)}</h1>"]
        if subtitle:
            self.parts.append(f"<p class='meta'>{html.escape(subtitle)}</p>")
        self.title = title

    def h2(self, t): self.parts.append(f"<h2>{html.escape(t)}</h2>")
    def h3(self, t): self.parts.append(f"<h3>{html.escape(t)}</h3>")
    def p(self, t): self.parts.append(f"<p>{html.escape(t)}</p>")
    def note(self, t): self.parts.append(f"<p class='note'>{html.escape(t)}</p>")
    def raw(self, h): self.parts.append(h)

    def table(self, df: pd.DataFrame, caption: str = "", floatfmt: str = "{:,.4g}", max_rows: int = 200):
        if df is None or len(df) == 0:
            self.note(f"{caption}: no data available.")
            return
        d = df.head(max_rows).copy()
        for c in d.columns:
            if pd.api.types.is_float_dtype(d[c]):
                d[c] = d[c].map(lambda x: "" if pd.isna(x) else floatfmt.format(x))
        h = d.to_html(index=False, border=0, escape=True, na_rep="")
        cap = f"<p class='note'>{html.escape(caption)}</p>" if caption else ""
        more = f"<p class='note'>Showing {max_rows} of {len(df)} rows.</p>" if len(df) > max_rows else ""
        self.parts.append(cap + f"<div class='tablewrap'>{h}</div>" + more)

    def figure(self, fig, caption: str = ""):
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=130, bbox_inches="tight", facecolor="white")
        b64 = base64.b64encode(buf.getvalue()).decode()
        self.parts.append(f"<img alt='{html.escape(caption)}' src='data:image/png;base64,{b64}'>")
        if caption:
            self.note(caption)

    def save(self, path: Path):
        doc = (f"<!doctype html><html lang='en'><head><meta charset='utf-8'>"
               f"<meta name='viewport' content='width=device-width,initial-scale=1'>"
               f"<title>{html.escape(self.title)}</title><style>{CSS}</style></head>"
               f"<body>{''.join(self.parts)}</body></html>")
        path.write_text(doc, encoding="utf-8")
        return path
