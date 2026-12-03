from __future__ import annotations

import html as _html
import re

import markdown as md

REPORT_CSS = """
.report-doc{font-family:"Times New Roman",Times,Georgia,serif;font-size:16px;line-height:1.55;
  color:#1f2933;max-width:960px;margin:0 auto;background:#fff}
.report-doc h1{font-size:1.9em;margin:0 0 .3em;padding-bottom:.25em;border-bottom:2px solid #1f2933}
.report-doc h2{font-size:1.3em;margin:1.7em 0 .5em;padding-bottom:.15em;border-bottom:1px solid #9aa5b1}
.report-doc p{text-align:justify;hyphens:auto;margin:.6em 0}
.report-doc li{text-align:justify;margin:.2em 0}
.report-doc img{max-width:100%;display:block;margin:1em auto;border:1px solid #d1d5db}
.report-doc table{border-collapse:collapse;border:0;margin:1em 0;width:100%;font-size:.95em}
.report-doc th,.report-doc td{border:0;border-left:none;border-right:none;padding:.35em .7em;text-align:left}
.report-doc th{border-top:2px solid #000;border-bottom:2px solid #000;font-weight:bold}
.report-doc tbody tr:last-child td{border-bottom:2px solid #000}
.report-doc td[align=right],.report-doc th[align=right]{text-align:right;font-variant-numeric:tabular-nums}
.report-doc .pos{color:#14532d}.report-doc .neg{color:#991b1b}
.report-doc blockquote{margin:.8em 0 .8em 2em;padding:0;border:0;background:none;
  font-style:italic;font-size:.95em;color:#374151}
.report-doc blockquote p{text-align:left}
.report-doc code{font-family:"Courier New",Courier,monospace;font-size:.82em;font-style:normal;
  background:#f3f4f6;border:1px solid #d1d5db;padding:.1em .35em;word-break:break-word}
.report-doc .note{font-variant:small-caps;font-weight:bold;font-style:normal;letter-spacing:.03em}
.report-doc hr{border:0;border-top:1px solid #1f2933;margin:2.2em 0 .8em}
"""

STANDALONE_CSS = ("body{margin:0;background:#e5e7eb;padding:2rem 1rem}"
                  ".report-doc{padding:2.2rem 2.6rem;box-shadow:0 1px 4px rgba(0,0,0,.18)}"
                  "@page{size:A4;margin:16mm 14mm}"
                  "@media print{body{background:#fff;padding:0}.report-doc{box-shadow:none;padding:0;max-width:none}"
                  ".report-doc h1,.report-doc h2{break-after:avoid}.report-doc tr,.report-doc img,"
                  ".report-doc blockquote{break-inside:avoid}.report-doc thead{display:table-header-group}"
                  ".report-doc img{max-height:230mm}.report-doc table{font-size:.9em}}")

_POS_SIGNALS = {"przewaga przesłanek pozytywnych"}
_NEG_SIGNALS = {"przewaga przesłanek negatywnych"}


def _color_cell(m):
    attrs, inner = m.group(1), m.group(2)
    text = _html.unescape(re.sub(r"<[^>]+>", "", inner)).strip().lower().replace("−", "-")
    cls = ""
    if text in _POS_SIGNALS:
        cls = "pos"
    elif text in _NEG_SIGNALS:
        cls = "neg"
    elif re.fullmatch(r"[+-]\d+(?:[.,]\d+)?%?", text):
        if text.startswith("+") and float(text.strip("+%").replace(",", ".")) != 0:
            cls = "pos"
        elif text.startswith("-") and float(text.strip("-%").replace(",", ".")) != 0:
            cls = "neg"
    return f'<td{attrs} class="{cls}">{inner}</td>' if cls else m.group(0)


_BAD_HREF = re.compile(r'href="\s*(?:javascript|data|vbscript):[^"]*"', re.I)


def safe_url(url):
    url = (url or "").strip()
    return url.replace(" ", "%20").replace("(", "%28").replace(")", "%29") if re.match(r"https?://", url, re.I) else ""


def md_escape(text):
    return re.sub(r"([\[\]()`*_|])", r"\\\1", text or "")


def render_body(markdown_text):
    body = md.markdown(markdown_text.replace("<", "&lt;"), extensions=["tables"])
    body = _BAD_HREF.sub('href="#"', body)
    body = re.sub(r"<td([^>]*)>(.*?)</td>", _color_cell, body, flags=re.S)
    body = re.sub(r"<strong>(\[[^\]<]+\])</strong>", r'<span class="note">\1</span>', body)
    return body.strip()


def render_document(title, markdown_text):
    return ("<!doctype html><html lang='pl'><head><meta charset='utf-8'>"
            "<meta name='viewport' content='width=device-width, initial-scale=1'>"
            f"<title>{_html.escape(title)}</title><style>{STANDALONE_CSS}{REPORT_CSS}</style></head>"
            f"<body><article class='report-doc'>{render_body(markdown_text)}</article></body></html>")
