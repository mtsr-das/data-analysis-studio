"""
Data Analysis Studio v2.3 - label standardisation proposals.

The app never rewrites category labels on its own. It proposes merges, the user
accepts or rejects each group, and only the accepted mapping is applied as a
reproducible cleaning step ("standardize_labels").

Matching is deliberately conservative:
  * case, surrounding whitespace and punctuation are always ignored for matching;
  * curated synonym tables handle the business/industry and Indian-city cases;
  * nothing is merged across two different canonical concepts (Finance is not
    FinTech, Healthcare is not Health & Wellness).
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

import pandas as pd

INDUSTRY_ALIASES: Dict[str, List[str]] = {
    "Transportation": [
        "transportation", "transport", "last mile transportation",
        "last-mile transportation", "last mile transport", "mobility",
        "ride hailing", "ride-hailing", "bike taxi", "shared mobility",
    ],
    "FinTech": ["fintech", "fin-tech", "financial technology", "financial technologies"],
    "Finance": [
        "finance", "financial services", "financial service", "banking",
        "non-banking financial company", "nbfc", "lending", "insurance",
    ],
    "E-Commerce": [
        "e-commerce", "ecommerce", "e commerce", "online retail",
        "online marketplace", "marketplace",
    ],
    "EdTech": ["edtech", "ed-tech", "education technology", "education"],
    "Healthcare": [
        "healthcare", "health care", "health-tech", "healthtech",
        "health tech", "medical technology", "medtech",
    ],
    "Health & Wellness": ["health and wellness", "health & wellness", "wellness", "fitness"],
    "Artificial Intelligence": [
        "artificial intelligence", "ai", "machine learning", "deep learning",
        "generative ai", "genai",
    ],
    "SaaS": ["saas", "software as a service", "software-as-a-service", "cloud software"],
    "Technology": ["technology", "tech", "information technology", "it", "it services"],
    "Software": ["software", "software development", "software products"],
    "B2B": ["b2b", "business to business", "business-to-business"],
    "B2B Marketing": ["b2b marketing"],
    "Advertising & Marketing": [
        "advertising", "marketing", "advertising, marketing", "advertising and marketing",
        "adtech", "ad-tech", "martech", "digital marketing",
    ],
    "Consumer Goods": [
        "consumer goods", "consumer products", "fmcg", "consumer electronics",
    ],
    "Food & Beverage": [
        "food and beverage", "food & beverage", "foodtech", "food tech",
        "food", "beverages", "b2b-focused foodtech startup",
    ],
    "Agriculture": ["agriculture", "agtech", "agri-tech", "agritech", "agri"],
    "Automobile": ["automobile", "automotive", "auto", "auto tech", "ev"],
    "Video Games": ["video games", "gaming", "games", "game development"],
    "Digital Media": ["digital media", "media", "new media", "content"],
    "Video": ["video", "video streaming", "video content"],
    "Social Media": ["social media", "social network", "social platform"],
    "Waste Management": ["waste management", "waste management service", "cleantech", "recycling"],
    "Customer Service": ["customer service", "customer service platform", "customer support"],
    "Retail": ["retail", "retail tech", "retailtech", "d2c", "direct to consumer"],
    "Luxury Label": ["luxury label", "luxury", "premium label"],
    "Deep-Tech": ["deep-tech", "deeptech", "deep tech"],
    "IoT": ["iot", "internet of things"],
    "Energy": ["energy", "renewable energy", "clean energy", "solar"],
    "Compliance": ["compliance", "regtech", "legal tech", "legaltech"],
    "Accounting": ["accounting", "accounting software", "bookkeeping"],
    "Aerospace": ["aerospace", "space tech", "spacetech", "aviation"],
    "Nanotechnology": ["nanotechnology", "nanotech", "materials science"],
    "Services": ["services", "service", "professional services"],
    "Education": ["education", "learning", "training"],
}

CITY_ALIASES: Dict[str, List[str]] = {
    "Bengaluru": [
        "bengaluru", "bangalore", "bengalooru", "kormangala", "koramangala",
        "whitefield", "indiranagar", "hsr layout", "electronic city",
        "jayanagar", "malleshwaram", "hebbal", "yelahanka", "btm layout",
    ],
    "Gurgaon": ["gurgaon", "gurugram"],
    "Delhi": ["delhi", "new delhi", "delhi ncr", "ncr", "ncr region"],
    "Mumbai": [
        "mumbai", "bombay", "andheri", "bandra", "chembur", "powai",
        "lower parel", "worli", "navi mumbai", "thane", "malad", "goregaon",
    ],
    "Chennai": ["chennai", "madras", "taramani", "guindy", "adyar"],
    "Hyderabad": ["hyderabad", "secunderabad", "gachibowli", "hitec city", "hitech city"],
    "Pune": ["pune", "poona", "hinjewadi"],
    "Noida": ["noida", "greater noida", "gautam buddha nagar"],
    "Kolkata": ["kolkata", "calcutta"],
    "Ahmedabad": ["ahmedabad", "gandhinagar"],
    "Jaipur": ["jaipur"],
    "Bhopal": ["bhopal"],
    "Amritsar": ["amritsar"],
    "Faridabad": ["faridabad"],
}

_INDUSTRY_HINTS = ("industry", "sector", "vertical", "category", "domain")
_CITY_HINTS = ("city", "location", "region", "state", "place", "town")
MULTI_VALUE_SEPARATORS = ("/", " and ", ",", "&")


def _norm(value: Any) -> str:
    text = str(value).strip().lower()
    text = re.sub(r"[_\-]+", " ", text)
    text = re.sub(r"[^\w\s&]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _table_for(column_name: str) -> Optional[Dict[str, List[str]]]:
    low = (column_name or "").lower()
    # A sub-vertical is a more specific free-text label; merging it through the
    # industry table would collapse genuinely different sub-categories.
    if "sub" in low:
        return None
    if any(h in low for h in _INDUSTRY_HINTS):
        return INDUSTRY_ALIASES
    if any(h in low for h in _CITY_HINTS):
        return CITY_ALIASES
    return None


def canonical_label(value: Any, column_name: str = "") -> str:
    table = _table_for(column_name)
    key = _norm(value)
    if table:
        for canonical, aliases in table.items():
            if key == _norm(canonical) or key in {_norm(a) for a in aliases}:
                return canonical
    return str(value).strip()


def _lookup_reverse(table: Dict[str, List[str]]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for canonical, aliases in table.items():
        out[_norm(canonical)] = canonical
        for alias in aliases:
            out[_norm(alias)] = canonical
    return out


def suggest_label_merges(series: pd.Series, column_name: str = "", min_count: int = 1) -> Dict[str, Any]:
    non_null = series.dropna().astype(str)
    if non_null.empty:
        return {"column": column_name, "table": "none", "n_labels": 0, "groups": [], "multi_value_labels": []}

    counts = non_null.str.strip().value_counts()
    table = _table_for(column_name)
    reverse = _lookup_reverse(table) if table else {}
    # Only a place column can hold "Mumbai/Bengaluru"; industry names legitimately
    # contain "and" and commas ("Food and Beverage", "Advertising, Marketing").
    multi_value: List[str] = []
    if table is CITY_ALIASES:
        multi_value = [
            lab for lab in counts.index
            if any(sep in lab.lower() for sep in MULTI_VALUE_SEPARATORS) and _norm(lab) not in reverse
        ]

    buckets: Dict[str, List[Dict[str, Any]]] = {}
    for label, count in counts.items():
        if int(count) < min_count:
            continue
        key = reverse.get(_norm(label))
        if key is None:
            key = _norm(label)
        buckets.setdefault(key, []).append({"label": label, "count": int(count)})

    groups: List[Dict[str, Any]] = []
    for key, members in buckets.items():
        if len(members) < 2:
            continue
        members = sorted(members, key=lambda m: (-m["count"], m["label"]))
        canonical = reverse.get(_norm(key)) or members[0]["label"]
        reason = "known synonym" if (table and _norm(key) in reverse) else "differs only in case, spacing or punctuation"
        groups.append({
            "canonical": canonical,
            "members": members,
            "merged_count": int(sum(m["count"] for m in members)),
            "reason": reason,
        })
    groups.sort(key=lambda g: (-len(g["members"]), -g["merged_count"]))

    if table is INDUSTRY_ALIASES:
        table_name = "industry"
    elif table is CITY_ALIASES:
        table_name = "city"
    elif table is None:
        table_name = "case-only"
    else:
        table_name = "none"

    return {
        "column": column_name,
        "table": table_name,
        "n_labels": int(counts.shape[0]),
        "groups": groups,
        "multi_value_labels": multi_value,
    }


def build_mapping(groups: List[Dict[str, Any]], accepted: List[int]) -> Dict[str, str]:
    mapping: Dict[str, str] = {}
    for idx in accepted:
        if 0 <= idx < len(groups):
            group = groups[idx]
            for member in group["members"]:
                if member["label"] != group["canonical"]:
                    mapping[member["label"]] = group["canonical"]
    return mapping


def near_duplicate_groups(series: pd.Series, column_name: str = "") -> List[Dict[str, Any]]:
    return [g for g in suggest_label_merges(series, column_name)["groups"] if len(g["members"]) >= 2]
