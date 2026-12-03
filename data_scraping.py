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

Cloudflare rate-limits sustained fetching, so the crawl runs at a deliberately
slow, randomized pace to stay under the threshold, and if a gate ever appears it
backs off like an HTTP 429 Retry-After and resumes. Every detail page is cached on
disk, so an interrupted run resumes exactly where it stopped and incremental runs
never re-fetch a meeting already seen.

Output (unchanged schema and paths):
  output/{year}/scraped_data/{institution_name} {year}.xlsx
Columns: full_name, Position, link, Identifier, date, Shape, Place, Duration,
         Subjects_covered, Specification, Assistant_Full_name, Assistant_Quality,
         Assistant_Works_for, Assistant_Represents

Public surface (unchanged): scrape_data(), structuring_data(df).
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

# polite crawl pacing (seconds between leylobby requests) and gate backoff
MIN_DELAY, MAX_DELAY = 7.0, 13.0
NAV_TIMEOUT = 60000
SELECTOR_TIMEOUT = 12000
GATE_COOLDOWN = 240          # seconds to wait out a Cloudflare gate (Retry-After style)
GATE_BUDGET = 8              # max gate waits per run before stopping (run is resumable)
GATED_MARKERS = ("preparando tu acceso", "procesando tu ingreso")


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
    def __init__(self, cache_path, headless=True):
        self.cache_path = cache_path
        self.cache = {}
        if os.path.exists(cache_path):
            try: self.cache = json.load(open(cache_path, encoding="utf-8"))
            except Exception: self.cache = {}
        self._pw = sync_playwright().start()
        self._browser = self._pw.chromium.launch(channel="chrome", headless=headless)
        self._ctx = self._browser.new_context(locale="es-CL")
        self._page = self._ctx.new_page()
        self._last = 0.0
        self._gate_waits = 0

    def close(self):
        try: self._browser.close()
        finally: self._pw.stop()

    def _save(self):
        os.makedirs(os.path.dirname(self.cache_path) or ".", exist_ok=True)
        tmp = self.cache_path + ".tmp"
        json.dump(self.cache, open(tmp, "w", encoding="utf-8"), ensure_ascii=False)
        os.replace(tmp, self.cache_path)

    def _wait(self):
        gap = random.uniform(MIN_DELAY, MAX_DELAY)
        dt = time.monotonic() - self._last
        if dt < gap:
            time.sleep(gap - dt)
        self._last = time.monotonic()

    def _once(self, url, wait_selector):
        self._wait()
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
            return "fail", None
        if any(m in html for m in GATED_MARKERS):
            return "gated", None
        return "ok", html

    def get(self, url, wait_selector="tbody tr"):
        """Fetch rendered HTML, respecting Cloudflare by cooling down on a gate and
        resuming. Returns html, or None once the run's gate budget is spent."""
        while True:
            status, html = self._once(url, wait_selector)
            if status == "ok":
                return html
            if status == "fail":
                return None
            if self._gate_waits >= GATE_BUDGET:
                log.error("gate budget spent; stopping (run is resumable via cache)")
                return None
            self._gate_waits += 1
            log.warning("Cloudflare gate -> waiting %ss (%s/%s) then resuming",
                        GATE_COOLDOWN, self._gate_waits, GATE_BUDGET)
            time.sleep(GATE_COOLDOWN)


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
        html = browser.get(url, wait_selector="tbody tr")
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
        html = browser.get(detail_url, wait_selector="div.col-12 table")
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
    expanded_df.drop(columns=[assistants_column], inplace=True)
    return expanded_df


def scrape_data(years=None, institutions=None,
                cache_path="output/leylobby_cache/detail.json", headless=True):
    """Scrape the 5 health institutions for the current year and write one Excel per
    institution/year, preserving the original schema and output paths."""
    current_year = datetime.datetime.now().year
    years = years or [current_year]
    institutions = institutions or INSTITUTIONS

    api = _InfoLobby()
    browser = _Browser(cache_path, headless=headless)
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

                base_rows, seen = [], set()
                for n, (pid, meta) in enumerate(officials.items(), 1):
                    for durl in _meeting_links(browser, inst_code, pid, year):
                        if durl in seen:
                            continue
                        seen.add(durl)
                        r = _scrape_meeting(browser, meta["name"], meta["position"], durl)
                        if r:
                            base_rows.append(r)
                    log.info("  [%s/%s] %s | meetings so far: %s",
                             n, len(officials), meta["name"][:30], len(seen))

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
                         out_file, len(df), len(seen), api_count)
    finally:
        browser.close()


# To run the scraper, simply call the function:
# scrape_data()
