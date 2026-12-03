from __future__ import annotations

import logging
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from .report_style import render_document

log = logging.getLogger(__name__)


class PdfError(RuntimeError):
    pass


_BROWSER_CANDIDATES = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
]
_BROWSER_NAMES = ["microsoft-edge", "msedge", "google-chrome", "google-chrome-stable",
                  "chromium", "chromium-browser", "chrome"]


def find_browser():
    env = os.environ.get("MA_BROWSER")
    if env and Path(env).exists():
        return env
    for p in _BROWSER_CANDIDATES:
        if Path(p).exists():
            return p
    for n in _BROWSER_NAMES:
        found = shutil.which(n)
        if found:
            return found
    return None


def _via_browser(html_path, pdf_path, browser, attempts=2):
    last = None
    for _ in range(attempts):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as profile:
            cmd = [browser, "--headless=new", "--disable-gpu", "--no-sandbox",
                   f"--user-data-dir={profile}", "--no-pdf-header-footer",
                   f"--print-to-pdf={pdf_path.resolve()}", html_path.resolve().as_uri()]
            try:
                subprocess.run(cmd, check=True, capture_output=True, timeout=90)
            except (subprocess.SubprocessError, OSError) as exc:
                last = PdfError(f"Przeglądarka nie wygenerowała PDF: {exc}")
                continue
        for _ in range(40):
            if pdf_path.exists() and pdf_path.stat().st_size >= 1000:
                return
            time.sleep(0.25)
        last = PdfError("Przeglądarka nie utworzyła poprawnego pliku PDF")
    raise last or PdfError("Przeglądarka nie utworzyła poprawnego pliku PDF")


def _via_xhtml2pdf(html_path, pdf_path):
    try:
        from xhtml2pdf import pisa
        from xhtml2pdf.default import DEFAULT_FONT
        from reportlab.pdfbase import pdfmetrics
        from reportlab.pdfbase.ttfonts import TTFont
        import matplotlib
    except ImportError as exc:
        raise PdfError("Brak przeglądarki Chrome/Edge i pakietu xhtml2pdf – zainstaluj jedno z nich "
                       '(pip install -e ".[pdf]")') from exc
    fonts = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    for name, file in (("MASerif", "DejaVuSerif.ttf"), ("MASerif-Bold", "DejaVuSerif-Bold.ttf"),
                       ("MASerif-Italic", "DejaVuSerif-Italic.ttf"),
                       ("MASerif-BoldItalic", "DejaVuSerif-BoldItalic.ttf"), ("MAMono", "DejaVuSansMono.ttf")):
        if name not in pdfmetrics.getRegisteredFontNames():
            pdfmetrics.registerFont(TTFont(name, str(fonts / file)))
    pdfmetrics.registerFontFamily("MASerif", normal="MASerif", bold="MASerif-Bold",
                                  italic="MASerif-Italic", boldItalic="MASerif-BoldItalic")
    DEFAULT_FONT["helvetica"] = "MASerif"
    html = html_path.read_text(encoding="utf-8")
    html = html.replace("font-family:\"Times New Roman\",Times,Georgia,serif", "font-family:MASerif")
    html = html.replace("<head>", "<head><style>@page{size:A4;margin:18mm}code{font-family:MAMono;"
                                  "font-size:8pt}body{font-size:10pt}</style>", 1)
    base = html_path.parent

    def resolve(uri, rel):
        p = Path(uri)
        return str(p if p.is_absolute() else (base / uri))

    with open(pdf_path, "wb") as fh:
        res = pisa.CreatePDF(html, dest=fh, encoding="utf-8", link_callback=resolve)
    if res.err:
        raise PdfError("xhtml2pdf zgłosił błędy podczas generowania PDF")


def markdown_to_pdf(title, markdown_text, base_dir, pdf_path):
    base_dir, pdf_path = Path(base_dir), Path(pdf_path)
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    html = render_document(title, markdown_text)
    tmp = base_dir / f".pdf_{pdf_path.stem}.html"
    tmp.write_text(html, encoding="utf-8")
    try:
        browser = find_browser()
        if browser:
            for attempt in (1, 2):
                try:
                    _via_browser(tmp, pdf_path, browser)
                    return str(pdf_path)
                except PdfError as exc:
                    if attempt == 2:
                        log.warning("PDF przez przeglądarkę nie powiódł się (%s) – próbuję xhtml2pdf", exc)
                    else:
                        time.sleep(1.0)
        _via_xhtml2pdf(tmp, pdf_path)
        return str(pdf_path)
    finally:
        tmp.unlink(missing_ok=True)


def report_pdf(report, reports_dir, force=False):
    reports_dir = Path(reports_dir)
    md_path = Path(report.get("path") or "")
    pdf_path = reports_dir / (md_path.stem + ".pdf" if md_path.name else f"{report['id']}.pdf")
    if pdf_path.exists() and not force:
        return str(pdf_path)
    return markdown_to_pdf(report["title"], report["markdown"], reports_dir, pdf_path)


def file_pdf(md_path, reports_dir, force=False):
    md_path = Path(md_path)
    pdf_path = Path(reports_dir) / (md_path.stem + ".pdf")
    if pdf_path.exists() and not force and pdf_path.stat().st_mtime >= md_path.stat().st_mtime:
        return str(pdf_path)
    text = md_path.read_text(encoding="utf-8")
    title = next((l[2:].strip() for l in text.splitlines() if l.startswith("# ")), md_path.stem)
    return markdown_to_pdf(title, text, reports_dir, pdf_path)
