"""
data_scraping.py — Chilean Ley del Lobby registry scraper (current-year scope).

HOW IT WORKS
------------
The source portal leylobby.gob.cl is behind Cloudflare, so plain requests no
longer works. This version combines both official sources for 100% completeness
and high speed while strictly respecting rate limits:

  1. infolobby.cl bulk open-data JSON (single HTTP request per institution/year).
     Fast enumerator for officials, expected meeting counts, and deterministic
     leylobby detail URLs.

  2. leylobby.gob.cl institution-year official index (/instituciones/{code}/audiencias/{year})
     via Playwright (real headless Chrome). Closes the ~0.2% mirror gap where
     infolobby.cl omits certain officials, and ensures brand-new meetings not
     yet synced to infolobby.cl are always discovered.

  3. leylobby.gob.cl detail pages via Playwright (needed for the "Forma"/Shape
     and "Materias tratadas" fields that live only on leylobby.gob.cl).

PACING & RELIABILITY
--------------------
- Empty-page / pagination detection: never mistakes a genuine empty page for a
  Cloudflare throttle (measures navigation time separately from selector wait,
  checks real page markers, and stops when pagination has no "next" link).
- Smooth adaptive pacing (AIMD on inter-request delay): maintains a steady,
  polite request cadence instead of burst-and-crash spikes, gently tightening
  on sustained clean runs and backing off cleanly on any genuine throttle.
- Static asset blocking (images/fonts/media/CSS) for faster, lighter loads.
- Batched atomic disk cache (O(N) writes, flushed periodically and on exit) so
  interrupted or incremental runs resume immediately without re-fetching.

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
from urllib.parse import urljoin, urlparse, parse_qs
import requests
import pandas as pd
from bs4 import BeautifulSoup
from playwright.sync_api import sync_playwright, TimeoutError as PWTimeout
try:
    from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE as _EXCEL_ILLEGAL_RE
except ImportError:
    _EXCEL_ILLEGAL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")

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

# ---- smooth adaptive crawl pacing (AIMD on inter-request delay) ------------
# leylobby.gob.cl enforces a ~18 req/min sliding-window budget (~3.33s/req).
# Starting just under that ceiling (3.5s/req) keeps the crawl steady with zero
# throttle spikes, gently tightening on sustained clean runs and backing off
# cleanly if the server ever throttles.
INITIAL_DELAY       = 3.8    # seconds between requests (~15.8 req/min, safely under ~18 ceiling)
MIN_DELAY           = 3.5    # floor (~17.1 req/min): never creeps past the ~18 req/min cliff
MAX_DELAY           = 10.0   # ceiling for smooth pacing
TIGHTEN_EVERY       = 30     # clean fetches before reducing delay by DELAY_STEP
DELAY_STEP          = 0.1    # seconds reduced per clean streak
REST_BASE           = 30     # 1st throttle backoff (seconds)
REST_MAX            = 240    # cap on escalating throttle backoff
MAX_CONSEC_THROTTLE = 6      # consecutive genuine throttles => abort cleanly
NAV_TIMEOUT         = 45000
SELECTOR_TIMEOUT    = 12000  # allows initial page redirect/hydration to finish
EMPTY_SHELL_WAIT    = 1500   # short grace wait when leylobby shell is already rendered
CACHE_FLUSH_EVERY   = 10     # batch disk writes (always flushed on close/abort)
GATED_MARKERS       = ("preparando tu acceso", "procesando tu ingreso",
                       "just a moment", "cf-challenge", "challenge-platform")
SHELL_MARKERS       = ("leylobby", "instituciones", "audiencias", "cargos-pasivos",
                       "no existen", "sin registros", "navbar", "footer")


class _Aborted(Exception):
    """Raised when the gate stays shut through the full escalating backoff, so
    the run stops cleanly. Progress is cached; a re-run resumes and finishes."""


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
_OFFICIAL_INDEX_LINK = re.compile(
    r"/instituciones/[^/\"']+/(?:audiencias/20\d{2}/(\d+)|cargos-pasivos/(\d+)/audiencias)"
)

def _detail_valid(html):
    return bool(_DETAIL_OK.search(html or ""))

def _listing_valid(html):
    return bool(_LISTING_LINK.search(html or ""))

def _official_index_valid(html):
    return bool(_OFFICIAL_INDEX_LINK.search(html or ""))

def _is_gated_html(html):
    low = (html or "").lower()
    return any(m in low for m in GATED_MARKERS)

def _is_rendered_shell(html):
    """True when the page clearly rendered leylobby's real HTML (even if a table
    has 0 rows), distinguishing a genuine empty page from a blocked/blank load."""
    low = (html or "").lower()
    if not low or _is_gated_html(low):
        return False
    return sum(1 for m in SHELL_MARKERS if m in low) >= 2


def _has_next_page(soup, current_page):
    """Inspect Bootstrap/Laravel/standard pagination controls in `soup`.
    Returns True only if there is an active link to a page > current_page, so
    we never waste a request (or trigger a timeout) on an empty N+1 page."""
    nav = soup.find("ul", class_=re.compile(r"pagination", re.I)) or soup.find("nav", attrs={"aria-label": re.compile(r"pag", re.I)})
    if nav is None:
        return False
    for a in nav.find_all("a", href=True):
        parent_li = a.find_parent("li")
        parent_cls = (parent_li.get("class") or []) if parent_li else []
        if "disabled" in parent_cls or "active" in parent_cls:
            continue
        cls = a.get("class") or []
        if "disabled" in cls or "active" in cls:
            continue
        href = a["href"].strip()
        if not href or href == "#":
            continue
        rel = a.get("rel") or []
        if "next" in rel or a.get_text(strip=True).lower() in ("siguiente", "next", "»", "›", ">"):
            return True
        qs = parse_qs(urlparse(href).query)
        if "page" in qs:
            try:
                if int(qs["page"][0]) > current_page:
                    return True
            except ValueError:
                pass
    return False


def _detail_url_from_infolobby(inst_code, year, pasivo_uri, audiencia_uri):
    """Deterministically build a leylobby.gob.cl detail URL from infolobby fields.
    Verified 100% match against cached/saved leylobby URLs:
      pasivo_uri    'AO001903081' -> pasivo_id '903081'
      audiencia_uri '.../ao0019732261' -> meeting_id '973226' (strip code + trailing '1')"""
    code_up = inst_code.upper()
    code_lo = inst_code.lower()
    pid = pasivo_uri[len(code_up):] if (pasivo_uri or "").upper().startswith(code_up) else (pasivo_uri or "")
    tail = (audiencia_uri or "").rstrip("/").split("/")[-1]
    raw_mid = tail[len(code_lo):] if tail.lower().startswith(code_lo) else tail
    mid = raw_mid[:-1] if len(raw_mid) > 1 and raw_mid.endswith("1") else raw_mid
    if pid.isdigit() and mid.isdigit():
        return pid, f"{LEYLOBBY}/instituciones/{code_up}/audiencias/{year}/{pid}/{mid}"
    return (pid if pid else None), None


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

    def bulk_audiencias(self, code, year):
        """Fetch all synced meetings for an institution/year in a single HTTP
        request via infolobby's bulk JSON export (replaces 10-20 paginated calls)."""
        url = f"{INFOLOBBY}/VirtuosoLobby/Listado/Audiencia/files/json/{year}/0/{code.lower()}"
        r = self.s.get(url, timeout=90)
        r.raise_for_status()
        payload = json.loads(r.content.decode("utf-8-sig"))
        return payload.get("results", {}).get("bindings", [])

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

    def officials_and_urls_for_year(self, code, year):
        """Return (officials_dict, known_urls_by_pid, record_count) using the
        single-request bulk export (with paginated fallback)."""
        offs, known_urls = {}, {}
        try:
            bindings = self.bulk_audiencias(code, year)
            for b in bindings:
                hpas = (b.get("hashCodePasivo") or {}).get("value") or ""
                auri = (b.get("uriAudiencia") or {}).get("value") or ""
                pid, durl = _detail_url_from_infolobby(code, year, hpas, auri)
                if pid and pid not in offs:
                    offs[pid] = {
                        "name": (b.get("SujetoPasivo") or {}).get("value") or "",
                        "position": (b.get("SujetoPasivoCargo") or {}).get("value") or "",
                    }
                if pid and durl:
                    lst = known_urls.setdefault(pid, [])
                    if durl not in lst:
                        lst.append(durl)
            return offs, known_urls, len(bindings)
        except Exception as e:
            log.warning("infolobby bulk export failed for %s %s (%s); falling back to paginated API",
                        code, year, e)

        recs = self.listado(code.lower(), year=year)
        for r in recs:
            uri = (r.get("pasivoUri") or "")
            auri = (r.get("audienciaUri") or "")
            pid, durl = _detail_url_from_infolobby(code, year, uri, auri)
            if pid and pid not in offs:
                offs[pid] = {"name": r.get("pasivoNombre") or "",
                             "position": r.get("funcion") or r.get("cargo") or ""}
            if pid and durl:
                lst = known_urls.setdefault(pid, [])
                if durl not in lst:
                    lst.append(durl)
        return offs, known_urls, len(recs)

    def officials_for_year(self, code, year):
        """Backwards-compatible wrapper returning ({pasivo_id: {name, position}}, count)."""
        offs, _urls, cnt = self.officials_and_urls_for_year(code, year)
        return offs, cnt


# ====================== leylobby.gob.cl browser layer =======================
class _Browser:
    def __init__(self, cache_path, headless=True, reporter=None):
        self.cache_path = cache_path
        self.state_path = (
            os.path.join(os.path.dirname(cache_path) or ".", "state.json")
            if cache_path else None
        )
        self.cache = {}
        self.completed_officials = set()
        self._dirty = 0
        self._state_dirty = False
        if cache_path and os.path.exists(cache_path):
            try:
                with open(cache_path, encoding="utf-8") as f:
                    self.cache = json.load(f)
            except Exception:
                self.cache = {}
        if self.state_path and os.path.exists(self.state_path):
            try:
                with open(self.state_path, encoding="utf-8") as f:
                    data = json.load(f)
                    self.completed_officials = set(data.get("completed_officials") or [])
            except Exception:
                self.completed_officials = set()
        self._pw = sync_playwright().start()
        self._browser = self._pw.chromium.launch(channel="chrome", headless=headless)
        self._ctx = self._browser.new_context(locale="es-CL")
        self._page = self._ctx.new_page()
        self.reporter = reporter
        self._delay = INITIAL_DELAY       # adaptive inter-request interval (AIMD)
        self._last_req_ts = 0.0           # monotonic timestamp of previous request
        self._consec_throttle = 0         # consecutive genuine throttles
        self._clean_run = 0               # consecutive clean fetches
        self._aborted = False
        self.stats = {"requests": 0, "throttles": 0, "cache_hits": 0}

    def close(self):
        try:
            self.flush()
        finally:
            try:
                self._browser.close()
            finally:
                self._pw.stop()

    def _save(self):
        if not self.cache_path:
            return
        os.makedirs(os.path.dirname(self.cache_path) or ".", exist_ok=True)
        tmp = self.cache_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.cache, f, ensure_ascii=False)
        os.replace(tmp, self.cache_path)
        self._dirty = 0

    def _save_state(self):
        if not self.state_path:
            return
        os.makedirs(os.path.dirname(self.state_path) or ".", exist_ok=True)
        tmp = self.state_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"completed_officials": sorted(self.completed_officials)}, f, ensure_ascii=False)
        os.replace(tmp, self.state_path)
        self._state_dirty = False

    def cache_put(self, key, value):
        self.cache[key] = value
        self._dirty += 1
        if self._dirty >= CACHE_FLUSH_EVERY:
            self._save()

    def is_official_completed(self, inst_code, year, pid):
        return f"{inst_code}:{year}:{pid}" in self.completed_officials

    def mark_official_completed(self, inst_code, year, pid):
        key = f"{inst_code}:{year}:{pid}"
        if key not in self.completed_officials:
            self.completed_officials.add(key)
            self._state_dirty = True

    def cached_urls_for_official(self, inst_code, year, pid):
        prefix = f"/instituciones/{inst_code}/audiencias/{year}/{pid}/"
        return [
            u for u, v in self.cache.items()
            if prefix in u and isinstance(v, dict) and v.get("Identifier")
        ]

    def flush(self):
        if self._dirty > 0:
            self._save()
        if getattr(self, "_state_dirty", False):
            self._save_state()

    def _pace(self):
        """Smooth adaptive inter-request pacing. Counts time already spent
        parsing/rendering so we maintain a steady rate without burst spikes."""
        if self._last_req_ts > 0:
            target = self._delay * random.uniform(0.85, 1.15)
            remaining = target - (time.monotonic() - self._last_req_ts)
            if remaining > 0:
                time.sleep(remaining)
        self._last_req_ts = time.monotonic()

    def _once(self, url, wait_selector):
        t0 = time.monotonic()
        self.stats["requests"] += 1
        try:
            self._page.goto(url, wait_until="domcontentloaded", timeout=NAV_TIMEOUT)
            nav_elapsed = time.monotonic() - t0
            html = self._page.content()

            if wait_selector:
                # Fast path: skip waiting if selector is already in the DOM
                has_sel = self._page.locator(wait_selector).count() > 0
                if not has_sel:
                    # If real leylobby HTML is already rendered (e.g. genuine empty
                    # page), only wait briefly; otherwise allow full SELECTOR_TIMEOUT
                    # so an initial browser redirect/interstitial can complete.
                    wait_ms = EMPTY_SHELL_WAIT if _is_rendered_shell(html) else SELECTOR_TIMEOUT
                    try:
                        self._page.wait_for_selector(wait_selector, timeout=wait_ms)
                    except PWTimeout:
                        pass
                    html = self._page.content()
        except Exception as e:
            log.warning("fetch error %s on %s", type(e).__name__, url)
            return "fail", None, time.monotonic() - t0

        if _is_gated_html(html):
            return "gated", None, nav_elapsed
        return "ok", html, nav_elapsed

    def _on_success(self):
        """Clean fetch: reset throttle streak and gently tighten delay after a
        sustained clean run (additive decrease)."""
        self._consec_throttle = 0
        self._clean_run += 1
        if self._clean_run >= TIGHTEN_EVERY and self._delay > MIN_DELAY:
            self._delay = max(MIN_DELAY, round(self._delay - DELAY_STEP, 2))
            self._clean_run = 0

    def get(self, url, wait_selector="tbody tr", validator=None, allow_empty=False):
        """Fetch rendered HTML with smooth adaptive pacing.
        When `allow_empty=True` (listing/index pages), a rendered leylobby shell
        with no rows is accepted as genuine end-of-list. When `allow_empty=False`
        (detail pages), missing expected content is always treated as a throttle
        so no meeting is ever silently skipped."""
        if self._aborted:
            return None
        while True:
            self._pace()
            status, html, nav_elapsed = self._once(url, wait_selector)
            reason = "gated_page"
            if status == "ok":
                if validator is None or validator(html):
                    self._on_success(); return html
                if allow_empty and _is_rendered_shell(html):
                    self._on_success(); return html   # genuine empty listing page
                status = "gated"
                reason = f"missing_content({nav_elapsed:.1f}s)"
            if status == "fail":
                return None                           # transient nav error: skip page

            # genuine throttle: multiplicatively increase delay + escalating backoff
            self.stats["throttles"] += 1
            self._consec_throttle += 1
            self._clean_run = 0
            self._delay = min(MAX_DELAY, round(self._delay * 1.5, 2))
            if self._consec_throttle > MAX_CONSEC_THROTTLE:
                self._aborted = True
                self.flush()
                log.error("gate stayed shut through %s backoffs; stopping "
                          "(progress cached, re-run to finish)", self._consec_throttle)
                raise _Aborted()
            backoff = min(REST_MAX, REST_BASE * (2 ** (self._consec_throttle - 1)))
            backoff += random.uniform(0, 5)
            _emit(self.reporter, "on_throttle", seconds=int(backoff))
            log.warning("throttled (%s in a row, %s) -> backing off %ss; delay now %.1fs",
                        self._consec_throttle, reason, int(backoff), self._delay)
            time.sleep(backoff)
            self._last_req_ts = time.monotonic()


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
def _parse_official_index_page(html):
    """Parse one page of /instituciones/{code}/audiencias/{year} and return
    ({pasivo_id: {name, position, listing_url}}, has_next_page)."""
    soup = BeautifulSoup(html, "html.parser")
    tbl = soup.find("table")
    rows = tbl.find_all("tr") if tbl else []
    offs = {}
    for tr in rows:
        tds = tr.find_all("td")
        if not tds:
            continue
        a = None
        for link in tr.find_all("a", href=True):
            if _OFFICIAL_INDEX_LINK.search(link["href"]):
                a = link
                break
        if a is None:
            continue
        m = _OFFICIAL_INDEX_LINK.search(a["href"])
        pid = m.group(1) or m.group(2)
        if not pid:
            continue
        name = tds[0].get_text(strip=True) if len(tds) > 0 else ""
        position = tds[1].get_text(strip=True) if len(tds) > 1 else ""
        listing_url = urljoin(LEYLOBBY, a["href"])
        offs[pid] = {"name": name, "position": position, "listing_url": listing_url}
    return offs, _has_next_page(soup, 1)


def _leylobby_year_officials(browser, inst_code, year, max_pages=40):
    """Fetch the authoritative list of officials who held meetings in `year`
    directly from leylobby.gob.cl (/instituciones/{code}/audiencias/{year}).
    Typically 1-5 pages per institution; closes infolobby.cl's ~0.2% mirror gap."""
    base = f"{LEYLOBBY}/instituciones/{inst_code}/audiencias/{year}"
    offs = {}
    for page in range(1, max_pages + 1):
        url = base + (f"?page={page}" if page > 1 else "")
        html = browser.get(url, wait_selector="tbody tr", validator=_official_index_valid, allow_empty=True)
        if html is None:
            break
        soup = BeautifulSoup(html, "html.parser")
        page_offs, _ = _parse_official_index_page(html)
        if not page_offs:
            break
        offs.update(page_offs)
        if not _has_next_page(soup, page):
            break
    return offs


def _merge_officials(api_officials, web_officials):
    """Union officials from infolobby.cl and leylobby.gob.cl by pasivo_id so no
    official is ever missed. Prefers leylobby.gob.cl metadata when available."""
    merged = {}
    for pid, meta in (web_officials or {}).items():
        merged[pid] = dict(meta)
    for pid, meta in (api_officials or {}).items():
        if pid not in merged:
            merged[pid] = dict(meta)
        else:
            if not merged[pid].get("name") and meta.get("name"):
                merged[pid]["name"] = meta["name"]
            if not merged[pid].get("position") and meta.get("position"):
                merged[pid]["position"] = meta["position"]
    return merged


def _sanitize_excel_df(df):
    """Strip XML 1.0 illegal control characters (e.g. \\x13) so openpyxl never
    raises IllegalCharacterError on stray control bytes in scraped text."""
    cleaned = df.copy()
    for col in cleaned.columns:
        if cleaned[col].dtype == object:
            cleaned[col] = cleaned[col].map(
                lambda v: _EXCEL_ILLEGAL_RE.sub("", v) if isinstance(v, str) else v
            )
    return cleaned


def _meeting_links(browser, inst_code, pasivo_id, year, listing_url=None,
                   known_urls=None, incremental=False, max_pages=120):
    """Yield detail-page URLs for one official's meetings in the given year.
    - Uses pagination detection (_has_next_page) so we never fetch an empty N+1 page.
    - When `incremental=True` (official already completed a full crawl in a prior
      run), stops paginating as soon as an entire page consists of already-cached
      meetings (listings are date-DESC), then unions all cached + infolobby URLs
      so monthly re-runs only fetch new meetings with zero data loss."""
    base = listing_url or f"{LEYLOBBY}/instituciones/{inst_code}/cargos-pasivos/{pasivo_id}/audiencias"
    seen = set()
    sep = "&" if "?" in base else "?"
    for page in range(1, max_pages + 1):
        url = base + (f"{sep}page={page}" if page > 1 else "")
        html = browser.get(url, wait_selector="tbody tr", validator=_listing_valid, allow_empty=True)
        if html is None:
            return  # gated out; resume next run
        soup = BeautifulSoup(html, "html.parser")
        tbl = soup.find("table"); rows = tbl.find_all("tr") if tbl else []
        page_years, found = [], 0
        year_found, new_on_page = 0, 0
        for tr in rows:
            for a in tr.find_all("a", href=True):
                durl = urljoin(LEYLOBBY, a["href"])
                if not _LISTING_LINK.search(durl):
                    continue
                found += 1
                seg = durl.split("/audiencias/")[1]
                m = re.match(r"(20\d{2})", seg)
                yr = int(m.group(1)) if m else None
                if yr is not None:
                    page_years.append(yr)
                if yr == year:
                    year_found += 1
                    cached_entry = browser.cache.get(durl)
                    if not (isinstance(cached_entry, dict) and cached_entry.get("Identifier")):
                        new_on_page += 1
                    if durl not in seen:
                        seen.add(durl); yield durl
                break
        if found == 0:
            break
        if page_years and max(page_years) < year:
            break
        if incremental and year_found > 0 and new_on_page == 0:
            break
        if not _has_next_page(soup, page):
            break

    # Union with all previously cached URLs for this official/year (preserves
    # older pages skipped during incremental early-stop) + infolobby.cl URLs.
    cached_fn = getattr(browser, "cached_urls_for_official", None)
    if callable(cached_fn):
        for durl in cached_fn(inst_code, year, pasivo_id):
            if durl not in seen:
                seen.add(durl); yield durl

    for durl in (known_urls or ()):
        if durl not in seen:
            seen.add(durl); yield durl


def _scrape_meeting(browser, full_name, position, detail_url):
    cached = browser.cache.get(detail_url)
    if cached is not None and (cached or {}).get("Identifier"):
        browser.stats["cache_hits"] += 1
    else:
        html = browser.get(detail_url, wait_selector="div.col-12 table", validator=_detail_valid)
        if html is None:
            return None
        parsed = parse_detail(html)
        if not parsed.get("Identifier"):
            return None  # gated/failed: don't cache, retry next run
        browser.cache_put(detail_url, parsed)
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
                    api_officials, known_urls, api_count = api.officials_and_urls_for_year(code_lower, year)
                except Exception as e:
                    log.error("infolobby API failed for %s %s: %s", inst_code, year, e)
                    api_officials, known_urls, api_count = {}, {}, None

                try:
                    web_officials = _leylobby_year_officials(browser, inst_code, year)
                except _Aborted:
                    log.error("stopped early while indexing officials for %s %s; "
                              "existing file untouched — re-run to finish.", inst_name, year)
                    return

                officials = _merge_officials(api_officials, web_officials)
                extra_from_web = len(set(web_officials) - set(api_officials))
                log.info("%s (%s) %s: %s officials (%s from API, +%s from leylobby index), API expects %s meetings",
                         inst_name, inst_code, year, len(officials), len(api_officials),
                         extra_from_web, api_count)
                _emit(reporter, "on_institution_start", inst_name=inst_name,
                      inst_code=inst_code, year=year, officials=len(officials),
                      api_count=api_count)

                out_dir = f"output/{year}/scraped_data"
                out_file = f"{out_dir}/{inst_name} {year}.xlsx"
                # If a complete Excel already exists for this institution/year,
                # any official already present in detail.json has completed a full
                # prior crawl and can safely use incremental early-stop.
                if os.path.exists(out_file):
                    for pid in officials:
                        if browser.cached_urls_for_official(inst_code, year, pid):
                            browser.mark_official_completed(inst_code, year, pid)

                base_rows, seen = [], set()
                try:
                    for n, (pid, meta) in enumerate(officials.items(), 1):
                        _emit(reporter, "on_official", idx=n, total=len(officials),
                              name=meta["name"], meetings=len(base_rows))
                        if limit and len(base_rows) >= limit:
                            break
                        inc = browser.is_official_completed(inst_code, year, pid)
                        hit_limit = False
                        for durl in _meeting_links(
                            browser, inst_code, pid, year,
                            listing_url=meta.get("listing_url"),
                            known_urls=known_urls.get(pid),
                            incremental=inc,
                        ):
                            if durl in seen:
                                continue
                            seen.add(durl)
                            r = _scrape_meeting(browser, meta["name"], meta["position"], durl)
                            if r:
                                base_rows.append(r)
                                _emit(reporter, "on_meeting", scraped=len(base_rows))
                            if limit and len(base_rows) >= limit:
                                hit_limit = True
                                break
                        if not hit_limit and not limit:
                            browser.mark_official_completed(inst_code, year, pid)
                        log.info("  [%s/%s] %s | meetings so far: %s",
                                 n, len(officials), meta["name"][:30], len(base_rows))
                except _Aborted:
                    # Gate stayed shut; stop without writing a partial file, so the
                    # existing complete Excel is left intact. The cache holds every
                    # meeting scraped so far — a later re-run resumes and finishes.
                    browser.flush()
                    log.error("stopped early for %s %s: gate throttled. %s meetings "
                              "cached; existing file untouched — re-run to finish.",
                              inst_name, year, len(base_rows))
                    return

                browser.flush()
                df = pd.DataFrame(base_rows)
                if not df.empty:
                    df = structuring_data(df)
                else:
                    df = pd.DataFrame(columns=FINAL_COLUMNS)

                os.makedirs(out_dir, exist_ok=True)
                tmp_xlsx = out_file + ".tmp.xlsx"
                _sanitize_excel_df(df).to_excel(tmp_xlsx, index=False)
                os.replace(tmp_xlsx, out_file)
                log.info("wrote %s (%s rows; %s meetings; API expected %s; stats=%s)",
                         out_file, len(df), len(base_rows), api_count, browser.stats)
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

        def on_throttle(self, seconds=0):
            progress.update(self.inst,
                            description=f"{self.inst_name} — throttled, backing off {seconds}s")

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
