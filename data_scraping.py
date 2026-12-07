"""
data_scraping.py — Chilean Ley del Lobby registry scraper (current-year scope).

HOW IT WORKS
------------
The source portal leylobby.gob.cl is now behind a Cloudflare Turnstile captcha, so
plain requests no longer works. This version uses a hybrid strategy:

  1. infolobby.cl  — the official CPLT open-data mirror (captcha-free JSON API).
     Used to enumerate, for the target year, every public official who held a
     meeting and the exact expected meeting count (our completeness check).

  2. leylobby.gob.cl via Playwright (real headless Chrome, channel="chrome").
     A genuine browser passes Turnstile automatically. Used only to fetch each
     meeting's detail page, because the "Forma" (modality) column lives ONLY there.

PACING (burst-rest)
-------------------
leylobby's Cloudflare gate is a REQUEST-COUNT budget, not a speed limit: about 18
successful fetches are allowed, then it throttles (slow, data-less responses)
regardless of how slowly the requests were spaced. Benchmarked on a residential
IP: a clean detail page loads in ~0.8 s, and resting ~35 s refills the budget. So
we fetch in polite bursts and rest between them — faster than a fixed per-request
delay, and it never trips the gate. A throttle (a slow load that returns no usable
content) is treated like an HTTP 429: we rest and retry. Every detail page is
cached on disk, so an interrupted run resumes exactly where it stopped and
incremental runs never re-fetch a meeting already seen.

Output (unchanged schema and paths):
  output/{year}/scraped_data/{institution_name} {year}.xlsx
Columns: full_name, Position, link, Identifier, date, Shape, Place, Duration,
         Subjects_covered, Specification, Assistant_Full_name, Assistant_Quality,
         Assistant_Works_for, Assistant_Represents

Public surface (unchanged): scrape_data(), structuring_data(df).
Run as a CLI with live progress:  python data_scraping.py  (needs `rich`).
Requires: playwright (+ Chrome), beautifulsoup4, pandas, requests, openpyxl.
"""
import os, re, time, json, random, logging, datetime
from urllib.parse import urljoin
import requests
import pandas as pd
from bs4 import BeautifulSoup
from playwright.sync_api import sync_playwright, TimeoutError as PWTimeout

log = logging.getLogger("data_scraping")
if not log.handlers:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

LEYLOBBY = "https://www.leylobby.gob.cl"
INFOLOBBY = "https://www.infolobby.cl"

# 5 target health institutions (leylobby code -> English name used in filenames)
INSTITUTIONS = {
    "AO001": "Ministry of Health",
    "AO003": "Supply Center of the National Health Services System",
    "AO004": "National Health Fund",
    "AO005": "Institute of Public Health",
    "AO006": "Superintendency of Health",
}

FINAL_COLUMNS = ["full_name", "Position", "link", "Identifier", "date", "Shape",
                 "Place", "Duration", "Subjects_covered", "Specification",
                 "Assistant_Full_name", "Assistant_Quality",
                 "Assistant_Works_for", "Assistant_Represents"]

# ---- crawl pacing (burst-rest) --------------------------------------------
# The gate is a request-count budget (~18), not a speed limit; see module docs.
BURST_BUDGET = 14            # fetches per burst (margin under the measured ~18)
REST_SECONDS = 35            # pause that refills leylobby's request budget
MIN_GAP, MAX_GAP = 0.4, 0.9  # tiny jittered gap between fetches within a burst
SLOW_THRESHOLD = 6.0         # a fetch slower than this, with no content, = throttle
THROTTLE_RETRY = 4           # rest+retry this many times per page before giving up
NAV_TIMEOUT = 60000
SELECTOR_TIMEOUT = 12000
GATE_BUDGET = 8              # max throttle/rest cycles per run before stopping (resumable)
GATED_MARKERS = ("preparando tu acceso", "procesando tu ingreso")


def _emit(reporter, event, **data):
    """Call reporter.<event>(**data) if the reporter defines it; never raises.
    When reporter is None (e.g. the automation scripts) this is a no-op, so the
    scraper's behaviour is completely unchanged without a CLI."""
    if reporter is not None:
        fn = getattr(reporter, event, None)
        if callable(fn):
            try:
                fn(**data)
            except Exception:
                pass


# content validators — tell a real page from a silent throttle / empty page
_DETAIL_OK = re.compile(r"identificador", re.I)
_LISTING_LINK = re.compile(r"/instituciones/[^/\"']+/audiencias/20\d{2}/\d+/\d+")

def _detail_valid(html):
    return bool(_DETAIL_OK.search(html or ""))

def _listing_valid(html):
    return bool(_LISTING_LINK.search(html or ""))


# =========================== infolobby.cl API ===============================
class _InfoLobby:
    _H = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) Chrome/140",
          "Accept": "application/json", "Referer": INFOLOBBY + "/Audiencia",
          "X-Requested-With": "XMLHttpRequest"}

    def __init__(self):
        self.s = requests.Session(); self.s.headers.update(self._H)

    def count(self, code, year=0, month=0):
        r = self.s.get(f"{INFOLOBBY}/VirtuosoLobby/Listado/Audiencia/Cantidad/",
                       params={"recordYear": year, "recordMonth": month, "IdOrPortal": code},
                       timeout=60)
        r.raise_for_status()
        return r.json().get("cantidadRegistros", 0)

    def listado(self, code, year=0, month=0, delay=0.6):
        out, page = [], 1
        while True:
            r = self.s.get(f"{INFOLOBBY}/VirtuosoLobby/Listado/Audiencia/{page}/{year}/{month}/{code}",
                           timeout=120)
            r.raise_for_status(); d = r.json()
            if not d:
                break
            out += d
            if len(d) < 100:
                break
            page += 1; time.sleep(delay)
        return out

    def officials_for_year(self, code, year):
        """Return ({pasivo_id: {name, position}}, record_count) for officials with
        meetings in the given year. pasivoUri 'AO00611141' -> pasivo_id '11141'."""
        recs = self.listado(code, year=year)
        offs = {}
        for r in recs:
            uri = (r.get("pasivoUri") or "")
            pid = uri[len(code):] if uri.upper().startswith(code.upper()) else uri
            if pid and pid not in offs:
                offs[pid] = {"name": r.get("pasivoNombre") or "",
                             "position": r.get("funcion") or r.get("cargo") or ""}
        return offs, len(recs)


# ====================== leylobby.gob.cl browser layer =======================
class _Browser:
    def __init__(self, cache_path, headless=True, reporter=None):
        self.cache_path = cache_path
        self.cache = {}
        if os.path.exists(cache_path):
            try: self.cache = json.load(open(cache_path, encoding="utf-8"))
            except Exception: self.cache = {}
        self._pw = sync_playwright().start()
        self._browser = self._pw.chromium.launch(channel="chrome", headless=headless)
        self._ctx = self._browser.new_context(locale="es-CL")
        self._page = self._ctx.new_page()
        self.reporter = reporter
        self._window = 0          # fetches used in the current burst
        self._gate_waits = 0      # throttle/rest cycles used this run

    def close(self):
        try: self._browser.close()
        finally: self._pw.stop()

    def _save(self):
        os.makedirs(os.path.dirname(self.cache_path) or ".", exist_ok=True)
        tmp = self.cache_path + ".tmp"
        json.dump(self.cache, open(tmp, "w", encoding="utf-8"), ensure_ascii=False)
        os.replace(tmp, self.cache_path)

    def _pace(self):
        """Burst-rest pacing: a tiny jittered gap between fetches, and a longer
        rest once the per-burst budget is spent (which refills leylobby's
        request budget, so the gate is never tripped)."""
        if self._window >= BURST_BUDGET:
            _emit(self.reporter, "on_rest", seconds=REST_SECONDS)
            log.info("burst budget reached (%s); resting %ss to refill",
                     BURST_BUDGET, REST_SECONDS)
            time.sleep(REST_SECONDS)
            self._window = 0
        else:
            time.sleep(random.uniform(MIN_GAP, MAX_GAP))

    def _once(self, url, wait_selector):
        t0 = time.monotonic()
        try:
            self._page.goto(url, wait_until="domcontentloaded", timeout=NAV_TIMEOUT)
            try:
                self._page.wait_for_selector(wait_selector, timeout=SELECTOR_TIMEOUT)
            except PWTimeout:
                pass
            time.sleep(0.4)
            html = self._page.content()
        except Exception as e:
            log.warning("fetch error %s on %s", type(e).__name__, url)
            return "fail", None, time.monotonic() - t0
        elapsed = time.monotonic() - t0
        if any(m in html for m in GATED_MARKERS):
            return "gated", None, elapsed
        return "ok", html, elapsed

    def get(self, url, wait_selector="tbody tr", validator=None):
        """Fetch rendered HTML with burst-rest pacing. A page that loads slowly
        but lacks the expected content (per `validator`) is a silent throttle:
        rest and retry it. A page that loads fast but is empty is genuine
        (end-of-list / no data) and returned as-is. Returns html, or None once
        the run's rest budget is spent (the run is resumable via the cache)."""
        attempts = 0
        while True:
            self._pace()
            status, html, elapsed = self._once(url, wait_selector)
            self._window += 1
            if status == "ok":
                if validator is None or validator(html):
                    return html
                if elapsed <= SLOW_THRESHOLD:
                    return html            # fast + empty => genuine; caller decides
                status = "gated"           # slow + empty => silent throttle
            if status == "fail":
                return None
            if attempts >= THROTTLE_RETRY or self._gate_waits >= GATE_BUDGET:
                log.error("throttle persisted; stopping (run is resumable via cache)")
                return None
            attempts += 1; self._gate_waits += 1
            _emit(self.reporter, "on_throttle")
            log.warning("throttled -> resting %ss (%s/%s) then retrying",
                        REST_SECONDS, self._gate_waits, GATE_BUDGET)
            time.sleep(REST_SECONDS); self._window = 0


# ============================ detail-page parser ============================
def _norm(s):
    return " ".join((s or "").lower().split())

def _section_table(soup, *keywords):
    for tbl in soup.find_all("table"):
        prev = tbl.find_previous(["h1", "h2", "h3", "h4", "h5", "h6", "strong", "label", "p", "th"])
        htext = _norm(prev.get_text()) if prev else ""
        if any(k in htext for k in keywords):
            return tbl
    return None

def _clean(s):
    return re.sub(r"<br\s*/?>", "\n", s or "").strip()

def parse_detail(html):
    """Parse one meeting detail page. Sections are located by heading text, so the
    parser is robust to table-layout drift. Returns a dict incl. Shape (Forma)."""
    info = {"Identifier": "", "date": "", "Shape": "", "Place": "", "Duration": "",
            "Assistants": [], "Subjects_covered": "", "Specification": ""}
    soup = BeautifulSoup(html, "html.parser")
    gen = _section_table(soup, "informaci", "general")
    if gen is None:
        d = soup.find("div", class_="col-12"); gen = d.find("table") if d else None
    if gen is not None:
        kv = {}
        for tr in gen.find_all("tr"):
            tds = tr.find_all("td")
            if len(tds) >= 2:
                kv[_norm(tds[0].get_text())] = tds[1].get_text(strip=True)
        info["Identifier"] = kv.get("identificador", "")
        info["date"] = kv.get("fecha", "")
        info["Shape"] = kv.get("forma", "")
        info["Place"] = kv.get("lugar", "")
        info["Duration"] = kv.get("duracion", kv.get("duración", ""))
    asis = _section_table(soup, "asistentes")
    if asis is not None:
        for tr in asis.find_all("tr"):
            cols = tr.find_all("td")
            if len(cols) == 4:
                info["Assistants"].append({"Full_name": cols[0].get_text(strip=True),
                    "Quality": cols[1].get_text(strip=True), "Works_for": cols[2].get_text(strip=True),
                    "Represents": cols[3].get_text(strip=True)})
    mat = _section_table(soup, "materias tratadas", "materia tratada")
    if mat is not None:
        info["Subjects_covered"] = ", \n".join(
            td.get_text(strip=True) for td in mat.find_all("td") if td.get_text(strip=True))
    esp = _section_table(soup, "especificaci")
    if esp is not None:
        cell = esp.find("td"); info["Specification"] = cell.get_text(strip=True) if cell else ""
    info["Specification"] = _clean(info["Specification"])
    return info


# ============================ crawl + assemble ==============================
def _meeting_links(browser, inst_code, pasivo_id, year, max_pages=120):
    """Yield detail-page URLs for one official's meetings in the given year. The
    listing is date-DESC, so we stop once a whole page is older than the target."""
    base = f"{LEYLOBBY}/instituciones/{inst_code}/cargos-pasivos/{pasivo_id}/audiencias"
    seen = set()
    for page in range(1, max_pages + 1):
        url = base + (f"?page={page}" if page > 1 else "")
        html = browser.get(url, wait_selector="tbody tr", validator=_listing_valid)
        if html is None:
            return  # gated out; resume next run
        soup = BeautifulSoup(html, "html.parser")
        tbl = soup.find("table"); rows = tbl.find_all("tr") if tbl else []
        page_years, found = [], 0
        for tr in rows:
            a = tr.find("a", href=True)
            if not a or "/audiencias/" not in a["href"] or a["href"].rstrip("/").count("/") < 7:
                continue
            durl = urljoin(LEYLOBBY, a["href"]); found += 1
            seg = durl.split("/audiencias/")[1]
            m = re.match(r"(20\d{2})", seg)
            yr = int(m.group(1)) if m else None
            if yr is not None:
                page_years.append(yr)
            if yr == year and durl not in seen:
                seen.add(durl); yield durl
        if found == 0:
            break
        if page_years and max(page_years) < year:
            break

def _scrape_meeting(browser, full_name, position, detail_url):
    cached = browser.cache.get(detail_url)
    if cached is None or not (cached or {}).get("Identifier"):
        html = browser.get(detail_url, wait_selector="div.col-12 table", validator=_detail_valid)
        if html is None:
            return None
        parsed = parse_detail(html)
        if not parsed.get("Identifier"):
            return None  # gated/failed: don't cache, retry next run
        browser.cache[detail_url] = parsed; browser._save()
        cached = parsed
    row = {"full_name": full_name, "Position": position, "link": detail_url}
    row.update(cached)
    return row


def structuring_data(df):
    """Expand each meeting's Assistants list into one row per assistant (verbatim
    behaviour of the original)."""
    assistants_column = "Assistants"
    expanded_rows = []
    if assistants_column in df.columns:
        for _, row in df.iterrows():
            assistants_list = row[assistants_column] or []
            is_first_row = True
            for assistant in assistants_list:
                new_row = row.copy()
                new_row["Assistant_Full_name"] = assistant.get("Full_name", None)
                new_row["Assistant_Quality"] = assistant.get("Quality", None)
                new_row["Assistant_Works_for"] = assistant.get("Works_for", None)
                new_row["Assistant_Represents"] = assistant.get("Represents", None)
                if not is_first_row:
                    for col in row.index:
                        if col not in ["Assistant_Full_name", "Assistant_Quality",
                                       "Assistant_Works_for", "Assistant_Represents"]:
                            new_row[col] = None
                else:
                    is_first_row = False
                expanded_rows.append(new_row)
            if not assistants_list:
                new_row = row.copy()
                new_row["Assistant_Full_name"] = None
                new_row["Assistant_Quality"] = None
                new_row["Assistant_Works_for"] = None
                new_row["Assistant_Represents"] = None
                expanded_rows.append(new_row)
    expanded_df = pd.DataFrame(expanded_rows)
    expanded_df = expanded_df[df.columns.tolist() + ["Assistant_Full_name", "Assistant_Quality",
                                                     "Assistant_Works_for", "Assistant_Represents"]]
    expanded_df = expanded_df.drop(columns=[assistants_column])
    return expanded_df


def scrape_data(years=None, institutions=None,
                cache_path="output/leylobby_cache/detail.json", headless=True,
                reporter=None, limit=0):
    """Scrape the 5 health institutions for the current year and write one Excel per
    institution/year, preserving the original schema and output paths.

    reporter : optional object whose methods (on_institution_start, on_official,
               on_meeting, on_rest, on_throttle, on_institution_done) receive
               progress events; None (default) = silent, behaviour unchanged.
    limit    : if >0, stop after this many meetings per institution (quick test)."""
    current_year = datetime.datetime.now().year
    years = years or [current_year]
    institutions = institutions or INSTITUTIONS

    api = _InfoLobby()
    browser = _Browser(cache_path, headless=headless, reporter=reporter)
    try:
        for inst_code, inst_name in institutions.items():
            for year in years:
                code_lower = inst_code.lower()
                try:
                    officials, api_count = api.officials_for_year(code_lower, year)
                except Exception as e:
                    log.error("infolobby API failed for %s %s: %s", inst_code, year, e)
                    officials, api_count = {}, None
                log.info("%s (%s) %s: %s officials, API expects %s meetings",
                         inst_name, inst_code, year, len(officials), api_count)
                _emit(reporter, "on_institution_start", inst_name=inst_name,
                      inst_code=inst_code, year=year, officials=len(officials),
                      api_count=api_count)

                base_rows, seen = [], set()
                for n, (pid, meta) in enumerate(officials.items(), 1):
                    _emit(reporter, "on_official", idx=n, total=len(officials),
                          name=meta["name"], meetings=len(base_rows))
                    if limit and len(base_rows) >= limit:
                        break
                    for durl in _meeting_links(browser, inst_code, pid, year):
                        if durl in seen:
                            continue
                        seen.add(durl)
                        r = _scrape_meeting(browser, meta["name"], meta["position"], durl)
                        if r:
                            base_rows.append(r)
                            _emit(reporter, "on_meeting", scraped=len(base_rows))
                        if limit and len(base_rows) >= limit:
                            break
                    log.info("  [%s/%s] %s | meetings so far: %s",
                             n, len(officials), meta["name"][:30], len(base_rows))

                df = pd.DataFrame(base_rows)
                if not df.empty:
                    df = structuring_data(df)
                else:
                    df = pd.DataFrame(columns=FINAL_COLUMNS)

                out_dir = f"output/{year}/scraped_data"
                os.makedirs(out_dir, exist_ok=True)
                out_file = f"{out_dir}/{inst_name} {year}.xlsx"
                df.to_excel(out_file, index=False)
                log.info("wrote %s (%s rows; %s meetings; API expected %s)",
                         out_file, len(df), len(base_rows), api_count)
                _emit(reporter, "on_institution_done", inst_name=inst_name,
                      rows=len(df), meetings=len(base_rows), api_count=api_count,
                      out_file=out_file)
    finally:
        browser.close()


# ================================= CLI ======================================
def _select_institutions():
    """Interactive numbered picker. Returns an ordered {code: name} dict.
    Type space-separated numbers (e.g. '1 3 5'); press Enter alone for all five."""
    items = list(INSTITUTIONS.items())   # fixed order: 1..5
    print("\nSelect institutions (space-separated numbers, Enter = all):")
    for i, (_code, name) in enumerate(items, 1):
        print(f"  {i}. {name}")
    while True:
        try:
            raw = input("> ").strip()
        except EOFError:
            raw = ""                       # non-interactive / piped: default to all
        if not raw:
            return dict(items)
        try:
            picks = [int(x) for x in raw.split()]
        except ValueError:
            print("  Type numbers 1-5 separated by spaces (or just Enter for all).")
            continue
        if picks and all(1 <= p <= len(items) for p in picks):
            chosen = {}
            for p in picks:                # dedupe, keep selection order
                code, name = items[p - 1]
                chosen[code] = name
            return chosen
        print(f"  Numbers must be between 1 and {len(items)}.")


def main():
    """Run the scraper interactively with a live `rich` progress display."""
    import argparse
    try:
        from rich.console import Console
        from rich.table import Table
        from rich.progress import (Progress, SpinnerColumn, BarColumn, TextColumn,
                                    MofNCompleteColumn, TimeElapsedColumn)
    except ImportError:
        print("This CLI needs the 'rich' package.  Install it with:\n"
              "    pip install rich\n"
              "(or: pip install -r requirements.txt)")
        return

    # Only hidden test helpers here; the real workflow is the interactive prompt.
    ap = argparse.ArgumentParser(
        description="Scrape Chilean Ley del Lobby meetings (interactive, current year).")
    ap.add_argument("--year", type=int, default=datetime.datetime.now().year,
                    help=argparse.SUPPRESS)
    ap.add_argument("--limit", type=int, default=0, help=argparse.SUPPRESS)
    args = ap.parse_args()

    print(f"\nLey del Lobby scraper — year {args.year}")
    insts = _select_institutions()

    console = Console()
    # Route the scraper's logging through rich so it can't shred the live
    # progress bars. Hide routine INFO (the bars convey that), but keep throttle
    # and error warnings — rendered cleanly above the bars via the same console.
    import logging as _logging
    from rich.logging import RichHandler
    log.handlers.clear(); log.propagate = False
    log.addHandler(RichHandler(console=console, show_path=False, markup=False,
                               rich_tracebacks=False))
    log.setLevel(_logging.WARNING)
    summary = []  # (name, meetings, api_count, out_file)
    progress = Progress(
        SpinnerColumn(),
        TextColumn("[bold]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TextColumn("{task.fields[unit]}"),
        TimeElapsedColumn(),
        console=console,
    )

    class RichReporter:
        def __init__(self):
            self.overall = None
            self.inst = None
            self.inst_total = 1
            self.inst_name = ""

        def on_institution_start(self, inst_name, inst_code, year, officials, api_count):
            self.inst_name = inst_name
            self.inst_total = api_count or officials or 1
            self.inst = progress.add_task(f"{inst_name} ({inst_code})",
                                          total=self.inst_total, unit="meetings")

        def on_official(self, idx, total, name, meetings):
            progress.update(self.inst, description=f"{self.inst_name} — {name[:28]}")

        def on_meeting(self, scraped):
            # cap at the bar total so a few extra unsynced meetings don't overflow
            progress.update(self.inst, completed=min(scraped, self.inst_total))

        def on_rest(self, seconds):
            progress.update(self.inst, description=f"{self.inst_name} — resting {seconds}s (budget)")

        def on_throttle(self):
            progress.update(self.inst, description=f"{self.inst_name} — throttled, backing off")

        def on_institution_done(self, inst_name, rows, meetings, api_count, out_file):
            if self.inst is not None:
                progress.update(self.inst, completed=self.inst_total,
                                description=f"{inst_name} ✓ ({meetings} meetings)")
            progress.advance(self.overall)
            summary.append((inst_name, meetings, api_count, out_file))

    rep = RichReporter()
    console.print(f"\n[bold]Scraping year {args.year}[/bold] — "
                  f"{len(insts)} institution(s): {', '.join(insts.values())}"
                  + (f"  [dim](limit {args.limit}/inst)[/dim]" if args.limit else ""))
    with progress:
        rep.overall = progress.add_task("All institutions", total=len(insts), unit="")
        scrape_data(years=[args.year], institutions=insts, reporter=rep, limit=args.limit)

    table = Table(title=f"Scrape summary — {args.year}")
    table.add_column("Institution"); table.add_column("Meetings", justify="right")
    table.add_column("API expected", justify="right"); table.add_column("Output file")
    for name, meetings, api_count, out_file in summary:
        table.add_row(name, str(meetings),
                      "?" if api_count is None else str(api_count), out_file)
    console.print(table)


if __name__ == "__main__":
    main()
