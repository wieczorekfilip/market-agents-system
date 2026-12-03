# Market Agents – wieloagentowy system analizy spółek GPW

Projekt **Market Agents** to system wieloagentowy z panelem WWW, który wspiera analizę spółek notowanych na Giełdzie Papierów Wartościowych w Warszawie.
Powstał jako praca inżynierska pt. *Autonomiczny system wieloagentowy do automatyzacji procesów analizy danych rynku papierów wartościowych*.

---

## Idea projektu

Analiza spółki wymaga zebrania wielu danych z różnych źródeł: notowań, sprawozdań finansowych i wiadomości z prasy.
W tym projekcie dzielą się tą pracą agenci: jeden pobiera dane, trzej wykonują analizę techniczną, fundamentalną i nastrojów w prasie,
a Redaktor składa z ich wyników raport. Agent Monitoringu sam wykrywa gwałtowne zdarzenia i powiadamia o nich użytkownika.

Raport pokazuje przesłanki sprzyjające i niesprzyjające. System nie wydaje rekomendacji kupna ani sprzedaży – decyzja należy do człowieka.

Całość została zaimplementowana w Pythonie. Model językowy (Google Gemini) jest opcjonalny – bez niego system działa na samych regułach.

---

## Struktura projektu

```
market_agents/     kod systemu (agenci, analizy, API, panel WWW)
tests/             testy automatyczne
tools/             macierz śledzenia wymagań
```


---

## Instrukcja uruchomienia


Aby uruchomić projekt lokalnie:

1. **Sklonuj repozytorium:**

    ```bash
    git clone https://github.com/wieczorekfilip/market-agents-system.git
    cd market-agents-system
    ```

2. **Utwórz i aktywuj środowisko wirtualne:**

    ```bash
    python -m venv .venv
    source .venv/bin/activate       # Linux/macOS
    .venv\Scripts\activate          # Windows
    ```

3. **Zainstaluj projekt i utwórz plik konfiguracji:**

    ```bash
    pip install -e ".[dev]"
    cp config.example.yaml config.yaml      # Linux/macOS
    copy config.example.yaml config.yaml    # Windows
    ```

4. **Ustaw darmowy klucz [Google Gemini](https://aistudio.google.com/apikey):**

    ```bash
    $env:GEMINI_API_KEY="twoj_klucz"         # Windows (PowerShell)
    ```

5. **Uruchom system z panelem WWW:**

    ```bash
    market-agents serve
    ```

    Panel jest dostępny pod adresem http://127.0.0.1:8000

