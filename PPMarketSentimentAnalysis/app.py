import math
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional, Tuple
from urllib.parse import quote_plus
import xml.etree.ElementTree as ET

import pandas as pd
import requests
import streamlit as st
import yfinance as yf

import nltk
from nltk.sentiment import SentimentIntensityAnalyzer


# ----------------------------
# Streamlit setup
# ----------------------------
st.set_page_config(page_title="Market PR Engine", layout="wide")
st.title("Market PR Engine")
st.caption("Multi-source financial news sentiment engine (Yahoo Finance + GDELT + RSS)")

HEADERS = {"User-Agent": "MarketPREngine/1.0"}
DEFAULT_TIMEOUT = 12

session = requests.Session()
session.headers.update(HEADERS)

# ----------------------------
# NLP setup
# ----------------------------
@st.cache_resource
def load_vader() -> SentimentIntensityAnalyzer:
    nltk.download("vader_lexicon", quiet=True)
    return SentimentIntensityAnalyzer()

vader = load_vader()

# ----------------------------
# Data model
# ----------------------------
@dataclass
class Article:
    source: str
    domain: str
    title: str
    url: str
    time_utc: datetime
    snippet: str


# ----------------------------
# Helpers
# ----------------------------
def clean(s: str) -> str:
    s = (s or "")
    s = re.sub(r"<[^>]+>", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

def now_utc() -> datetime:
    return datetime.now(timezone.utc)

def safe_get(url: str, params: Optional[dict] = None, timeout: int = DEFAULT_TIMEOUT) -> Tuple[Optional[requests.Response], Optional[str]]:
    try:
        r = session.get(url, params=params, timeout=timeout)
        if r.status_code != 200:
            return None, f"HTTP {r.status_code}"
        return r, None
    except Exception as e:
        return None, str(e)

def parse_domain(url: str) -> str:
    url = url or ""
    m = re.match(r"^https?://([^/]+)", url)
    dom = (m.group(1).lower() if m else "")
    return dom.replace("www.", "")

def recency_weight(dt: datetime, half_life_hours: float) -> float:
    if half_life_hours <= 0:
        return 1.0
    age_hours = max(0.0, (now_utc() - dt).total_seconds() / 3600.0)
    return 0.5 ** (age_hours / half_life_hours)

def sentiment_score(text: str) -> float:
    try:
        return float(vader.polarity_scores(text or "")["compound"])
    except Exception:
        return 0.0

def relevance_weight(text: str, ticker: str, company: str) -> float:
    text_u = (text or "").upper()
    t = (ticker or "").upper().strip()
    c = (company or "").upper().strip()

    count = 0
    if t:
        count += len(re.findall(rf"\b{re.escape(t)}\b", text_u))
    if c and len(c) >= 3:
        count += len(re.findall(rf"\b{re.escape(c)}\b", text_u))

    return 1.0 + min(0.6, 0.15 * count)

def domain_weight(domain: str, weights: Dict[str, float]) -> float:
    d = (domain or "").lower()
    for k, v in weights.items():
        if k in d:
            return float(v)
    return 1.0


# ----------------------------
# Score scaling
# ----------------------------
def scale_pr(avg_sent: float) -> float:
    x = max(-1.0, min(1.0, float(avg_sent)))
    if abs(x) < 1e-9:
        return 0.0
    return 10.0 * (1.0 if x > 0 else -1.0) * (abs(x) ** 0.60)


# ----------------------------
# Fix 1: make negative events actually push the score negative
# Reason: headlines alone often read neutral/positive even when the story is bad.
# This adds a small rule-based adjustment for common crisis terms.
# ----------------------------
NEG_EVENT_TERMS = [
    "probe", "investigation", "investigating", "lawsuit", "sued", "settlement",
    "recall", "defect", "crash", "fatal", "death", "injury", "fire",
    "fraud", "scandal", "antitrust", "doj", "sec", "charged", "indicted",
    "fine", "penalty", "ban", "halt", "shutdown",
    "layoff", "layoffs", "job cuts", "cuts jobs", "cuts", "plunge", "slump",
    "miss", "misses", "downgrade", "downgraded", "warning", "warns",
    "delay", "delays", "shortfall", "weak demand", "decline", "drops"
]

POS_EVENT_TERMS = [
    "beats", "beat", "surge", "record", "upgrade", "upgraded", "raises forecast",
    "profit jumps", "wins", "award", "cleared", "approval", "approved"
]

def event_adjustment(text: str) -> float:
    """
    Returns a small adjustment in [-0.45, +0.25].
    This is intentionally bounded so it guides sentiment instead of replacing it.
    """
    t = (text or "").lower()

    neg_hits = 0
    for term in NEG_EVENT_TERMS:
        if term in t:
            neg_hits += 1

    pos_hits = 0
    for term in POS_EVENT_TERMS:
        if term in t:
            pos_hits += 1

    adj = 0.0
    if neg_hits > 0:
        adj -= min(0.45, 0.10 * neg_hits)
    if pos_hits > 0:
        adj += min(0.25, 0.06 * pos_hits)

    return max(-0.45, min(0.25, adj))


# ----------------------------
# Source weights
# ----------------------------
DEFAULT_DOMAIN_WEIGHTS = {
    "reuters.com": 1.30,
    "bloomberg.com": 1.25,
    "wsj.com": 1.18,
    "ft.com": 1.15,
    "forbes.com": 1.05,
    "businessinsider.com": 1.00,
    "finance.yahoo.com": 0.95,
    "news.google.com": 0.95,
    "reddit.com": 0.85,
}

def parse_domain_weights(text: str) -> Dict[str, float]:
    out = {}
    for line in (text or "").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip().lower()
        try:
            out[k] = float(v.strip())
        except Exception:
            continue
    return out


# ----------------------------
# Yahoo Finance (always used)
# ----------------------------
def fetch_yahoo_news(ticker: str, max_items: int) -> List[Article]:
    out: List[Article] = []
    ticker = (ticker or "").strip().upper()
    if not ticker:
        return out

    try:
        t = yf.Ticker(ticker)
        news = t.news or []
        for item in news[:max_items]:
            title = clean(item.get("title", ""))
            link = clean(item.get("link", ""))
            ts = item.get("providerPublishTime", None)

            dt = now_utc()
            if isinstance(ts, (int, float)) and ts > 0:
                dt = datetime.fromtimestamp(ts, tz=timezone.utc)

            if not title and not link:
                continue

            out.append(
                Article(
                    source="Yahoo Finance",
                    domain="finance.yahoo.com",
                    title=title or "(no title)",
                    url=link,
                    time_utc=dt,
                    snippet=title,
                )
            )
    except Exception:
        pass

    return out


# ----------------------------
# GDELT DOC + CONTEXT (snippets)
# ----------------------------
GDELT_DOC = "https://api.gdeltproject.org/api/v2/doc/doc"
GDELT_CONTEXT = "https://api.gdeltproject.org/api/v2/context/context"

def build_query(ticker: str, company: str) -> str:
    parts = []
    if ticker:
        parts.append(f'"{ticker}"')
    if company:
        parts.append(f'"{company}"')
    if not parts:
        parts = ['""']
    return "(" + " OR ".join(parts) + ") sourcelang:english"

def fetch_gdelt_with_context(ticker: str, company: str, hours_back: int, max_items: int) -> List[Article]:
    out: List[Article] = []
    ticker = (ticker or "").strip().upper()
    company = (company or "").strip()

    end = now_utc()
    start = end - timedelta(hours=max(1, int(hours_back)))

    query = build_query(ticker, company)
    start_str = start.strftime("%Y%m%d%H%M%S")
    end_str = end.strftime("%Y%m%d%H%M%S")

    params_doc = {
        "query": query,
        "mode": "artlist",
        "format": "json",
        "startdatetime": start_str,
        "enddatetime": end_str,
        "maxrecords": str(int(max_items)),
        "sort": "datedesc",
    }
    r_doc, err_doc = safe_get(GDELT_DOC, params=params_doc)
    if err_doc or r_doc is None:
        return out

    doc_articles = []
    try:
        data = r_doc.json()
        doc_articles = data.get("articles", []) or []
    except Exception:
        return out

    snippet_by_url: Dict[str, str] = {}
    params_ctx = {
        "query": query,
        "mode": "artlist",
        "format": "json",
        "startdatetime": start_str,
        "enddatetime": end_str,
        "maxrecords": str(int(max_items)),
        "sort": "datedesc",
    }
    r_ctx, err_ctx = safe_get(GDELT_CONTEXT, params=params_ctx)
    if not err_ctx and r_ctx is not None:
        try:
            ctx_data = r_ctx.json()
            for ca in ctx_data.get("articles", []) or []:
                u = clean(ca.get("url", ""))
                s = clean(ca.get("context", "")) or clean(ca.get("snippet", ""))
                if u and s and u not in snippet_by_url:
                    snippet_by_url[u] = s
        except Exception:
            pass

    for a in doc_articles[:max_items]:
        try:
            title = clean(a.get("title", ""))
            url = clean(a.get("url", ""))
            domain = clean(a.get("domain", "")).lower() or parse_domain(url)

            seendate = a.get("seendate", "")
            dt = end
            if isinstance(seendate, str) and len(seendate) >= 14:
                try:
                    dt = datetime.strptime(seendate[:14], "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
                except Exception:
                    dt = end

            snippet = snippet_by_url.get(url, "")
            text = snippet if snippet else title

            if not title and not url:
                continue

            out.append(
                Article(
                    source="GDELT",
                    domain=domain,
                    title=title or "(no title)",
                    url=url,
                    time_utc=dt,
                    snippet=text,
                )
            )
        except Exception:
            continue

    return out


# ----------------------------
# Fix 2: Google News RSS publisher extraction
# This makes rows show Reuters, Forbes, etc instead of "Google News RSS".
# ----------------------------
def parse_rss_datetime(s: str) -> datetime:
    try:
        import email.utils
        dt = email.utils.parsedate_to_datetime(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except Exception:
        return now_utc()

def fetch_google_news_rss(ticker: str, company: str, max_items: int) -> List[Article]:
    out: List[Article] = []
    ticker = (ticker or "").strip().upper()
    company = (company or "").strip()

    q_parts = []
    if company:
        q_parts.append(company)
    if ticker:
        q_parts.append(ticker)
        q_parts.append(f"{ticker} stock")
        q_parts.append(f"{ticker} shares")
        q_parts.append(f"{ticker} earnings")

    query = " OR ".join([f'"{p}"' for p in q_parts if p])
    if not query:
        return out

    rss_url = f"https://news.google.com/rss/search?q={quote_plus(query)}&hl=en-US&gl=US&ceid=US:en"
    r, err = safe_get(rss_url)
    if err or r is None:
        return out

    try:
        root = ET.fromstring(r.text)
        channel = root.find("channel")
        if channel is None:
            return out

        items = channel.findall("item") or []
        for it in items[:max_items]:
            raw_title = clean(it.findtext("title") or "")
            link = clean(it.findtext("link") or "")
            pub = clean(it.findtext("pubDate") or "")
            desc = clean(it.findtext("description") or "")

            dt = parse_rss_datetime(pub)
            text = desc if desc else raw_title

            publisher = "Google News"
            title = raw_title
            if " - " in raw_title:
                left, right = raw_title.rsplit(" - ", 1)
                if right.strip():
                    publisher = right.strip()
                if left.strip():
                    title = left.strip()

            if not title and not link:
                continue

            out.append(
                Article(
                    source=publisher,
                    domain=parse_domain(link) or "news.google.com",
                    title=title or "(no title)",
                    url=link,
                    time_utc=dt,
                    snippet=text,
                )
            )
    except Exception:
        return out

    return out


# ----------------------------
# Collection strategy
# ----------------------------
def collect_articles(ticker: str, company: str, lookback_hours: int, max_items_each: int) -> List[Article]:
    collected: List[Article] = []

    collected.extend(fetch_yahoo_news(ticker, max_items=max_items_each))

    windows = [lookback_hours, max(lookback_hours, 168), 720]
    for w in windows:
        collected.extend(fetch_gdelt_with_context(ticker, company, hours_back=w, max_items=max_items_each))
        if len(collected) >= 30:
            break

    if len(collected) < 15:
        collected.extend(fetch_google_news_rss(ticker, company, max_items=max_items_each))

    uniq: Dict[Tuple[str, str], Article] = {}
    for a in collected:
        key = (a.url or "", a.title or "")
        if key not in uniq:
            uniq[key] = a

    if not uniq:
        uniq[("none", "none")] = Article(
            source="System",
            domain="",
            title="No articles returned by providers at this moment",
            url="",
            time_utc=now_utc(),
            snippet="",
        )

    return list(uniq.values())


# ----------------------------
# Analysis
# ----------------------------
def analyze_articles(
    articles: List[Article],
    ticker: str,
    company: str,
    half_life_hours: float,
    domain_weights: Dict[str, float],
) -> pd.DataFrame:
    cols = [
        "time_utc",
        "source",
        "domain",
        "title",
        "snippet_used",
        "url",
        "sentiment",
        "event_adj",
        "sentiment_final",
        "w_domain",
        "w_recency",
        "w_relevance",
        "weight",
        "weighted_sentiment",
    ]

    rows = []
    for a in articles:
        try:
            text = clean(a.snippet) if a.snippet else clean(a.title)
            text = text if text else clean(a.title)

            base = sentiment_score(text)
            adj = event_adjustment((a.title or "") + " " + (text or ""))
            final_sent = max(-1.0, min(1.0, base + adj))

            dom = a.domain or parse_domain(a.url) or ""
            w_d = domain_weight(dom, domain_weights)
            w_r = recency_weight(a.time_utc, half_life_hours=half_life_hours)
            w_rel = relevance_weight((a.title or "") + " " + (text or ""), ticker, company)

            w = w_d * w_r * w_rel

            rows.append(
                {
                    "time_utc": a.time_utc,
                    "source": a.source,
                    "domain": dom,
                    "title": a.title,
                    "snippet_used": text,
                    "url": a.url,
                    "sentiment": base,
                    "event_adj": adj,
                    "sentiment_final": final_sent,
                    "w_domain": w_d,
                    "w_recency": w_r,
                    "w_relevance": w_rel,
                    "weight": w,
                    "weighted_sentiment": final_sent * w,
                }
            )
        except Exception:
            continue

    return pd.DataFrame(rows, columns=cols)

def compute_score(df: pd.DataFrame) -> Tuple[float, float]:
    if df.empty:
        return 0.0, 0.0
    total_w = float(df["weight"].sum())
    if total_w <= 1e-9:
        return 0.0, 0.0
    avg = float(df["weighted_sentiment"].sum() / total_w)
    avg = max(-1.0, min(1.0, avg))
    return avg, scale_pr(avg)


# ----------------------------
# UI
# ----------------------------
st.sidebar.header("Controls")
ticker = st.sidebar.text_input("Ticker", "TSLA").strip().upper()
company = st.sidebar.text_input("Company name", "Tesla").strip()

lookback = st.sidebar.slider("Lookback window (hours)", 24, 336, 72, 24)
max_items_each = st.sidebar.slider("Max items per source", 25, 250, 120, 5)
half_life = st.sidebar.slider("Recency half-life (hours)", 4, 96, 24, 2)

st.sidebar.subheader("Domain weights (editable)")
weights_text = st.sidebar.text_area(
    "Format: domain_fragment=weight",
    value="\n".join([f"{k}={v}" for k, v in DEFAULT_DOMAIN_WEIGHTS.items()]),
    height=170,
)
domain_weights = parse_domain_weights(weights_text) or DEFAULT_DOMAIN_WEIGHTS

run = st.sidebar.button("Run analysis", type="primary")

if run:
    if not ticker:
        st.error("Enter a ticker.")
        st.stop()

    with st.status("Collecting real articles (Yahoo Finance, GDELT, RSS)...", expanded=False) as status:
        articles = collect_articles(ticker, company, lookback_hours=int(lookback), max_items_each=int(max_items_each))
        status.update(label=f"Collected {len(articles)} unique articles", state="complete")

    with st.status("Scoring sentiment from headlines plus snippets...", expanded=False) as status:
        df = analyze_articles(
            articles=articles,
            ticker=ticker,
            company=company,
            half_life_hours=float(half_life),
            domain_weights=domain_weights,
        )
        avg_sent, pr = compute_score(df)
        status.update(label="Scoring complete", state="complete")

    c1, c2, c3 = st.columns(3)
    c1.metric("PR Score", f"{pr:.2f}", help="Scaled to [-10, +10] from weighted sentiment")
    c2.metric("Weighted sentiment avg", f"{avg_sent:.3f}", help="In [-1, +1], before scaling")
    c3.metric("Articles scored", f"{len(df)}")

    st.divider()

    st.subheader("Source breakdown")
    if not df.empty:
        st.dataframe(
            df.groupby(["source"]).size().reset_index(name="count").sort_values("count", ascending=False),
            use_container_width=True,
        )

    st.subheader("Top articles driving the score")
    if not df.empty:
        top = df.copy()
        top["impact"] = top["weighted_sentiment"].abs()
        top = top.sort_values("impact", ascending=False).head(15)
        show = top[["time_utc", "source", "domain", "title", "sentiment", "event_adj", "sentiment_final", "weight", "weighted_sentiment", "url"]]
        st.dataframe(show, use_container_width=True)

    st.divider()

    st.subheader("Trend over time")
    if not df.empty:
        df2 = df.copy()
        df2["time_utc"] = pd.to_datetime(df2["time_utc"], utc=True, errors="coerce")
        df2 = df2.dropna(subset=["time_utc"]).sort_values("time_utc")
        if len(df2) >= 2:
            series = (
                df2.set_index("time_utc")["weighted_sentiment"]
                .rolling("6H", min_periods=1)
                .mean()
            )
            st.line_chart(series)
        else:
            st.info("Not enough points for a trend line yet. See the tables above.")

    st.divider()

    st.subheader("All articles (most recent first)")
    st.dataframe(df.sort_values("time_utc", ascending=False), use_container_width=True)

    csv = df.to_csv(index=False).encode("utf-8")
    st.download_button("Download CSV", data=csv, file_name=f"{ticker}_market_pr_engine.csv", mime="text/csv")

    st.divider()

    st.subheader("What the PR score means")
    st.write(
        "The PR Score is a real-time snapshot of how positive or negative the current news cycle is for the company. "
        "Each article is scored for sentiment using the headline plus any available snippet text, then weighted so newer coverage matters more, "
        "higher-credibility publishers matter more, and articles that mention the ticker or company more directly matter more. "
        "The final score is scaled from -10 to +10. Positive values indicate a more positive media tone, negative values indicate a more negative media tone, "
        "and values near 0 indicate mixed coverage."
    )

else:
    st.info("Enter a ticker and click Run analysis.")
    st.write("Tip: add an accurate company name to improve relevance matching.")
