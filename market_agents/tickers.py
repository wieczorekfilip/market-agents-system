from __future__ import annotations

import re
import unicodedata

COMPANIES = {
    "orlen": ("PKN.WA", "Orlen"),
    "pkn": ("PKN.WA", "Orlen"),
    "pkn orlen": ("PKN.WA", "Orlen"),
    "pko": ("PKO.WA", "PKO Bank Polski"),
    "pko bp": ("PKO.WA", "PKO Bank Polski"),
    "pko bank polski": ("PKO.WA", "PKO Bank Polski"),
    "cd projekt": ("CDR.WA", "CD Projekt"),
    "cdprojekt": ("CDR.WA", "CD Projekt"),
    "cdr": ("CDR.WA", "CD Projekt"),
    "kghm": ("KGH.WA", "KGHM Polska Miedź"),
    "pzu": ("PZU.WA", "PZU"),
    "allegro": ("ALE.WA", "Allegro.eu"),
    "lpp": ("LPP.WA", "LPP"),
    "dino": ("DNP.WA", "Dino Polska"),
    "pekao": ("PEO.WA", "Bank Pekao"),
    "erste": ("EBP.WA", "Erste Bank Polska"),
    "erste bank": ("EBP.WA", "Erste Bank Polska"),
    "santander": ("EBP.WA", "Erste Bank Polska"),
    "mbank": ("MBK.WA", "mBank"),
    "ing bank": ("ING.WA", "ING Bank Śląski"),
    "ing bank slaski": ("ING.WA", "ING Bank Śląski"),
    "millennium": ("MIL.WA", "Bank Millennium"),
    "bnp paribas": ("BNP.WA", "BNP Paribas Bank Polska"),
    "handlowy": ("BHW.WA", "Bank Handlowy"),
    "citi handlowy": ("BHW.WA", "Bank Handlowy"),
    "alior": ("ALR.WA", "Alior Bank"),
    "bos": ("BOS.WA", "Bank Ochrony Środowiska"),
    "xtb": ("XTB.WA", "XTB"),
    "kruk": ("KRU.WA", "Kruk"),
    "orange polska": ("OPL.WA", "Orange Polska"),
    "cyfrowy polsat": ("CPS.WA", "Cyfrowy Polsat"),
    "jsw": ("JSW.WA", "Jastrzębska Spółka Węglowa"),
    "bogdanka": ("LWB.WA", "LW Bogdanka"),
    "budimex": ("BDX.WA", "Budimex"),
    "mirbud": ("MRB.WA", "Mirbud"),
    "kety": ("KTY.WA", "Grupa Kęty"),
    "pge": ("PGE.WA", "PGE"),
    "tauron": ("TPE.WA", "Tauron"),
    "enea": ("ENA.WA", "Enea"),
    "pepco": ("PCO.WA", "Pepco Group"),
    "zabka": ("ZAB.WA", "Żabka Group"),
    "eurocash": ("EUR.WA", "Eurocash"),
    "text": ("TXT.WA", "Text S.A."),
    "livechat": ("TXT.WA", "Text S.A."),
    "asseco": ("ACP.WA", "Asseco Poland"),
    "asseco poland": ("ACP.WA", "Asseco Poland"),
    "benefit systems": ("BFT.WA", "Benefit Systems"),
    "grupa azoty": ("ATT.WA", "Grupa Azoty"),
    "azoty": ("ATT.WA", "Grupa Azoty"),
    "11 bit": ("11B.WA", "11 bit studios"),
    "11 bit studios": ("11B.WA", "11 bit studios"),
    "playway": ("PLW.WA", "PlayWay"),
    "ten square games": ("TEN.WA", "Ten Square Games"),
    "dom development": ("DOM.WA", "Dom Development"),
    "asbis": ("ASB.WA", "ASBISc Enterprises"),
    "amica": ("AMC.WA", "Amica"),
    "vrg": ("VRG.WA", "VRG"),
    "gielda papierow wartosciowych": ("GPW.WA", "GPW"),
}

NO_INFLECT = {"text"}
NAMES_BY_TICKER = {t: n for t, n in COMPANIES.values()}

_TICKER_RE = re.compile(r"\b([A-Z]{1,5}(?:\.[A-Z]{1,3})?)\b")
_STOPWORDS = {"I", "A", "W", "Z", "O", "DO", "NA", "CZY", "JAK", "AI", "LLM", "RSI", "MACD",
              "PE", "EPS", "ROE", "USA", "GPW", "WIG", "ETF", "CEO", "IPO", "OK", "PLN", "USD",
              "EUR", "PDF", "API", "SMA", "EMA", "ATR", "OBV", "Q", "TO", "THE", "AND", "OR"}


def strip_accents(text):
    norm = unicodedata.normalize("NFKD", text.replace("ł", "l").replace("Ł", "L"))
    return "".join(c for c in norm if not unicodedata.combining(c))


def resolve_company(query):
    plain = strip_accents(query).lower()
    for alias in sorted(COMPANIES, key=len, reverse=True):
        ticker = COMPANIES[alias][0]
        suffix = "[a-z]{0,3}" if ticker.endswith(".WA") and len(alias) >= 4 and alias not in NO_INFLECT else ""
        if re.search(rf"(?<![a-z0-9]){re.escape(alias)}{suffix}(?![a-z0-9])", plain):
            return COMPANIES[alias]
    for m in _TICKER_RE.finditer(query):
        cand = m.group(1)
        if cand in _STOPWORDS:
            continue
        return normalize_ticker(cand), NAMES_BY_TICKER.get(normalize_ticker(cand), cand)
    return "", ""


def normalize_ticker(ticker):
    t = ticker.strip().upper()
    if not t:
        return ""
    if "." in t:
        return t
    return f"{t}.WA"


def display_name(ticker):
    return NAMES_BY_TICKER.get(ticker, ticker)


_LEGAL = re.compile(r"[\s,]+(s\.?\s?a\.?|sp[oó]łka akcyjna|sp[oó]lka akcyjna|n\.?v\.?|s\.?e\.?|plc|ag|"
                    r"ab \(publ\)|inc\.?|ltd\.?|limited|a\.?\s?s\.?|d\.?\s?d\.?)\s*$", re.I)
GENERIC_FIRST = {"bank", "banku", "grupa", "spolka", "polska", "polski", "przedsiebiorstwo", "zaklad",
                 "zaklady", "towarzystwo", "fabryka", "the", "powszechna", "powszechny", "kasa"}


def clean_company_name(name):
    prev = None
    name = (name or "").strip()
    while prev != name:
        prev, name = name, _LEGAL.sub("", name).strip()
    return name


def search_terms(ticker, name):
    base = ticker.split(".")[0]
    terms = {base}
    name = clean_company_name(name)
    if name and name != ticker:
        terms.add(name)
        first = name.split()[0]
        if len(first) >= 4 and strip_accents(first).lower() not in GENERIC_FIRST:
            terms.add(first)
    return sorted(terms, key=len, reverse=True)
