from __future__ import annotations

import logging
import re
from dataclasses import asdict, dataclass

from .data.sources import DiskCache
from .tickers import strip_accents

log = logging.getLogger(__name__)

DUAL_LISTED_DEFAULT = ["SAN.WA", "UCG.WA", "CEZ.WA", "MOL.WA", "KRK.WA"]


@dataclass
class Listing:
    symbol: str
    name: str
    segment: str
    market_cap: float | None = None
    currency: str = ""


SECTORS = {
    "banki": {"label": "Banki", "pattern": r"\bbank(i|ow|ach|ami|owy|owe|owego|owym|owa|owych|owosc\w*)?\b",
              "sector": "Financial Services", "industries": ["Banks—Regional", "Banks—Diversified"]},
    "ubezpieczenia": {"label": "Ubezpieczenia", "pattern": r"ubezpiecz",
                      "sector": "Financial Services",
                      "industries": ["Insurance—Diversified", "Insurance—Life", "Insurance—Property & Casualty",
                                     "Insurance—Reinsurance", "Insurance—Specialty", "Insurance Brokers"]},
    "finanse": {"label": "Usługi finansowe (bez banków i ubezpieczycieli)",
                "pattern": r"(sektor\w*|spolk\w*|instytucj\w*|branz\w*) finansow|rynk\w* kapitalow|windykac|maklersk|fundusz\w* inwestycyjn",
                "sector": "Financial Services",
                "industries": ["Capital Markets", "Credit Services", "Asset Management",
                               "Financial Data & Stock Exchanges", "Financial Conglomerates", "Mortgage Finance"]},
    "energetyka": {"label": "Energetyka i użyteczność publiczna", "pattern": r"energetyk|energetycz|uzytecznosc|\boze\b|odnawialn",
                   "sector": "Utilities", "industries": []},
    "paliwa": {"label": "Paliwa, ropa i gaz", "pattern": r"paliw|naftow|rafiner|\bropa\b|\bropy\b|gazow\w* (spolk|sektor)|petrochem",
               "sector": "Energy", "industries": []},
    "surowce": {"label": "Surowce i górnictwo", "pattern": r"gornict|gornicz|surowc|wydobyw|\bmiedz|weglow|kopalni|hutnic|metal\w* (przemysl|spolk|sektor)",
                "sector": "Basic Materials",
                "industries": ["Copper", "Coking Coal", "Gold", "Silver", "Steel", "Aluminum",
                               "Other Industrial Metals & Mining", "Other Precious Metals & Mining"]},
    "chemia": {"label": "Chemia", "pattern": r"chemi|nawoz",
               "sector": "Basic Materials", "industries": ["Chemicals", "Specialty Chemicals", "Agricultural Inputs"]},
    "gry": {"label": "Producenci gier", "pattern": r"gamedev|\bgier\b|\bgry\b|gaming|producent\w* gier|tworc\w* gier|wydawc\w* gier",
            "sector": "Communication Services", "industries": ["Electronic Gaming & Multimedia"]},
    "telekomunikacja": {"label": "Telekomunikacja i media", "pattern": r"telekom|operator\w* (komork|telekom)|\bmedia\b|medialn|nadawc",
                        "sector": "Communication Services",
                        "industries": ["Telecom Services", "Broadcasting", "Publishing", "Entertainment",
                                       "Advertising Agencies", "Internet Content & Information"]},
    "informatyka": {"label": "Informatyka i technologie", "pattern": r"informaty|\bit\b|software|oprogramowan|spolk\w* technologiczn|sektor\w* technologiczn",
                    "sector": "Technology", "industries": []},
    "handel": {"label": "Handel i dobra konsumpcyjne", "pattern": r"\bhandel|handlow|detaliczn|odziez|e-?commerce|retail|sklep",
               "sector": "Consumer Cyclical", "industries": []},
    "spozywczy": {"label": "Żywność, napoje i dobra podstawowe", "pattern": r"spozywcz|zywnos|napoj|browar|rolnicz|dyskont",
                  "sector": "Consumer Defensive", "industries": []},
    "budownictwo": {"label": "Budownictwo i infrastruktura", "pattern": r"budowla|budownict|infrastruktur",
                    "sector": "Industrials", "industries": ["Engineering & Construction", "Building Products & Equipment",
                                                           "Infrastructure Operations"]},
    "nieruchomosci": {"label": "Deweloperzy i nieruchomości", "pattern": r"dewelop|nieruchomos",
                      "sector": "Real Estate", "industries": []},
    "zdrowie": {"label": "Ochrona zdrowia i farmacja", "pattern": r"farmac|\bleki\b|\blekow\b|medyczn|ochron\w* zdrow|biotech",
                "sector": "Healthcare", "industries": []},
    "przemysl": {"label": "Przemysł", "pattern": r"przemysl\w*|zbrojeni|obronn|logistyk|transport",
                 "sector": "Industrials", "industries": []},
}

SECTOR_INTENT = re.compile(r"sektor|branz|najlepsz|najgorsz|ranking|porownaj|porownanie|ktor\w* (spolk|bank)|"
                           r"\bspolk\w* z\b|wszystki|cal\w* (sektor|branz)|zestawien")


def detect_sector(query):
    t = strip_accents(query).lower()
    for key, s in SECTORS.items():
        if re.search(s["pattern"], t):
            return key
    return None


def has_sector_intent(query):
    return bool(SECTOR_INTENT.search(strip_accents(query).lower()))


def _segment(short_name):
    m = re.search(r"\bC\.(X[A-Z]{3})\b", short_name or "")
    return m.group(1) if m else "?"


class GpwUniverse:
    def __init__(self, settings):
        self.settings = settings
        self.cache = DiskCache(settings.data["cache_dir"], ttl_min=7 * 24 * 60)
        self._all: list[Listing] | None = None

    @property
    def cfg(self):
        return self.settings.raw.get("gpw", {}) or {}

    @property
    def excluded(self):
        return {s.upper() for s in (self.cfg.get("exclude") or DUAL_LISTED_DEFAULT)}

    def _screen(self, extra=None, limit=1500):
        import yfinance as yf
        q = yf.EquityQuery("eq", ["exchange", "WSE"])
        if extra is not None:
            q = yf.EquityQuery("and", [q, extra])
        out = []
        for offset in range(0, limit, 250):
            res = yf.screen(q, offset=offset, size=250, sortField="intradaymarketcap", sortAsc=False)
            quotes = res.get("quotes", [])
            for x in quotes:
                sym = str(x.get("symbol", ""))
                if not sym.endswith(".WA"):
                    continue
                out.append(Listing(sym, x.get("longName") or x.get("shortName") or sym,
                                   _segment(x.get("shortName", "")), x.get("marketCap"),
                                   x.get("financialCurrency") or ""))
            if len(quotes) < 250:
                break
        return out

    def all(self):
        if self._all is not None:
            return self._all
        cached = self.cache.get("gpw_universe_v2")
        if cached is not None:
            self._all = [Listing(**d) for d in cached]
            return self._all
        try:
            self._all = self._screen()
            self.cache.set("gpw_universe_v2", [asdict(x) for x in self._all])
        except Exception as exc:
            log.warning("Lista spółek GPW niedostępna: %s", exc)
            self._all = []
        return self._all

    def is_domestic(self, item):
        return item.segment != "XGLO" and item.symbol.upper() not in self.excluded

    def listed(self):
        return [x for x in self.all() if self.is_domestic(x)]

    def check(self, symbol):
        sym = (symbol or "").upper()
        if not sym.endswith(".WA"):
            return False, (f"„{symbol}” nie jest spółką notowaną na GPW. System analizuje wyłącznie spółki z "
                           "Giełdy Papierów Wartościowych w Warszawie (np. PKN.WA, CDR, „Orlen”).")
        items = {x.symbol.upper(): x for x in self.all()}
        if not items:
            return True, ""
        it = items.get(sym)
        if it is None:
            return False, f"Nie znaleziono „{symbol}” na liście spółek GPW (sprawdź ticker)."
        if it.segment == "XGLO":
            return False, (f"{it.name} ({sym}) to zagraniczna spółka z segmentu GlobalConnect – system "
                           "analizuje tylko spółki notowane na GPW.")
        if sym in self.excluded:
            return False, (f"{it.name} ({sym}) ma notowanie podstawowe na giełdzie zagranicznej – system "
                           "analizuje spółki notowane tylko na GPW.")
        return True, ""

    def name(self, symbol):
        for x in self.all():
            if x.symbol.upper() == symbol.upper():
                return x.name
        return ""

    def sector_members(self, key, include_newconnect=False, min_market_cap=0.0,
                       limit=12):
        s = SECTORS[key]
        ck = f"gpw_sector_v2:{key}"
        rows = self.cache.get(ck)
        if rows is None:
            import yfinance as yf
            flt = yf.EquityQuery("eq", ["sector", s["sector"]])
            if s["industries"]:
                flt = yf.EquityQuery("is-in", ["industry", *s["industries"]])
            rows = [asdict(x) for x in self._screen(flt, limit=500)]
            self.cache.set(ck, rows)
        out = []
        for d in rows:
            it = Listing(**d)
            if not self.is_domestic(it):
                continue
            if it.segment == "XNCO" and not include_newconnect:
                continue
            if min_market_cap and (it.market_cap or 0) < min_market_cap:
                continue
            out.append(it)
        out.sort(key=lambda x: -(x.market_cap or 0))
        return out[:limit]
