import os
import math
import logging
import threading
from typing import Callable, List, Dict, Any, Optional, Tuple
import datetime

log = logging.getLogger(__name__)

# Optional similarity callback injected by outer ML adapter (keeps core/ free of sentence_transformers)
_embedding_similarity_provider: Optional[Callable[[List[str]], List[List[float]]]] = None
_embedding_model_lock = threading.Lock()
_ENABLE_NEWS_EMBEDDINGS = os.getenv("ENABLE_NEWS_EMBEDDINGS", "false").lower() == "true"


def register_embedding_similarity_provider(
    provider: Optional[Callable[[List[str]], List[List[float]]]]
) -> None:
    """Register an optional similarity matrix provider from outer adapter layers."""
    global _embedding_similarity_provider
    with _embedding_model_lock:
        _embedding_similarity_provider = provider


def _get_embedding_model():
    if not _ENABLE_NEWS_EMBEDDINGS:
        return None
    with _embedding_model_lock:
        return _embedding_similarity_provider


def calculate_freshness(age_hours: int, category: Any) -> Tuple[float, str]:
    """
    Calculate freshness score and reason based on category-aware decay curves.
    """
    if age_hours < 0:
        age_hours = 0

    cat_val = str(getattr(category, "value", category))
    cat_key = cat_val.strip().lower()

    if cat_key in {"risk_sentiment", "earnings", "risk sentiment"}:
        # Fast Exponential Decay (Half-life ~ 24h, fully stale at 48h)
        if age_hours <= 12:
            return 1.0, f"Fresh {cat_val} (<=12h)"
        elif age_hours <= 24:
            return 0.75, f"Recent {cat_val} (12-24h)"
        elif age_hours <= 48:
            return 0.25, f"Fading {cat_val} (24-48h)"
        else:
            return 0.05, f"Stale {cat_val} (>48h)"

    elif cat_key in {"policy", "liquidity", "geopolitics"}:
        # Slow Linear Decay (Half-life ~ 15-30 days)
        if age_hours <= 168: # 7 days
            return 1.0, f"Current {cat_val} (<=7d)"
        elif age_hours <= 720: # 30 days
            decay = max(0.2, 1.0 - ((age_hours - 168) / (720 - 168)) * 0.8)
            return round(decay, 2), f"Maturing {cat_val} (7-30d)"
        else:
            return 0.1, f"Old {cat_val} (>30d)"

    else:
        # Default medium decay (Growth, Inflation)
        if age_hours <= 72: # 3 days
            return 1.0, f"Recent {cat_val} (<=3d)"
        elif age_hours <= 336: # 14 days
            decay = max(0.3, 1.0 - ((age_hours - 72) / (336 - 72)) * 0.7)
            return round(decay, 2), f"Maturing {cat_val} (3-14d)"
        else:
            return 0.1, f"Old {cat_val} (>14d)"


def calculate_event_confidence(sources_count: int) -> float:
    """
    Calculate event confidence using log-scale saturation.
    3-5 tier-1 sources max out the confidence score.
    """
    if sources_count <= 0:
        return 0.0
    # Cap at ~5 sources
    cap = 5.0
    val = math.log1p(sources_count) / math.log1p(cap)
    return round(min(1.0, val), 2)


def canonicalize_source(source_name: str) -> str:
    """Normalize source names for grouping and priority."""
    name = source_name.lower().strip()
    if "bloomberg" in name:
        return "Bloomberg"
    if "reuters" in name:
        return "Reuters"
    if "wsj" in name or "wall street journal" in name:
        return "WSJ"
    if "cnbc" in name:
        return "CNBC"
    if "ft" in name or "financial times" in name:
        return "Financial Times"
    if "yahoo finance" in name:
        return "Yahoo Finance"
    if "investing.com" in name:
        return "Investing.com"
    return source_name.strip()


def _get_source_tier(canonical_name: str) -> int:
    """Return tier (1 = Highest)."""
    tier_1 = {"Bloomberg", "Reuters", "WSJ", "Financial Times"}
    tier_2 = {"CNBC", "Yahoo Finance", "Investing.com"}
    if canonical_name in tier_1:
        return 1
    if canonical_name in tier_2:
        return 2
    return 3


def _jaccard_similarity(text1: str, text2: str) -> float:
    set1 = set(text1.lower().split())
    set2 = set(text2.lower().split())
    if not set1 or not set2:
        return 0.0
    return len(set1.intersection(set2)) / len(set1.union(set2))


def group_similar_news(news_items: List[Dict[str, Any]], threshold: float = 0.75) -> List[List[Dict[str, Any]]]:
    """
    Group similar news items to deduplicate and prevent echo chamber.
    Fallback to Jaccard similarity if embedding model is not available.
    Expects news_items to have keys: 'title', 'source', 'published_at'
    """
    if not news_items:
        return []

    sim_provider = _get_embedding_model()
    sim_matrix: Optional[List[List[float]]] = None

    if sim_provider is not None:
        try:
            titles = [item.get('title', '') for item in news_items]
            sim_matrix = sim_provider(titles)
        except Exception as e:
            log.error(f"Error during embedding similarity generation: {e}")
            sim_matrix = None

    clusters = []
    used_indices = set()

    for i in range(len(news_items)):
        if i in used_indices:
            continue

        current_cluster = [news_items[i]]
        used_indices.add(i)

        for j in range(i + 1, len(news_items)):
            if j in used_indices:
                continue

            if sim_matrix is not None:
                try:
                    sim_score = float(sim_matrix[i][j])
                except Exception:
                    sim_score = _jaccard_similarity(news_items[i].get('title', ''), news_items[j].get('title', ''))
            else:
                # Fallback to Jaccard
                # Lower threshold for Jaccard since it's stricter
                sim_score = _jaccard_similarity(news_items[i].get('title', ''), news_items[j].get('title', ''))

            eff_threshold = threshold if sim_matrix is not None else max(0.4, threshold - 0.3)
            
            if sim_score >= eff_threshold:
                current_cluster.append(news_items[j])
                used_indices.add(j)
                
        clusters.append(current_cluster)
        
    return clusters


def select_representative_news(cluster: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Select the best representative title based on tier and recency.
    """
    if not cluster:
        return {}
        
    if len(cluster) == 1:
        rep = cluster[0].copy()
        rep['sources_count'] = 1
        return rep
        
    # Sort by (tier ASC, published_at DESC)
    def sort_key(item):
        canon = canonicalize_source(item.get('source', ''))
        tier = _get_source_tier(canon)
        # Handle naive or missing dates by assigning a very old date for sorting
        pub = item.get('published_at')
        if not pub:
            pub_dt = datetime.datetime.min.replace(tzinfo=datetime.timezone.utc)
        elif isinstance(pub, str):
            try:
                clean_pub = pub.replace("Z", "+00:00")
                pub_dt = datetime.datetime.fromisoformat(clean_pub)
                if pub_dt.tzinfo is None:
                    pub_dt = pub_dt.replace(tzinfo=datetime.timezone.utc)
            except Exception:
                pub_dt = datetime.datetime.min.replace(tzinfo=datetime.timezone.utc)
        elif isinstance(pub, datetime.datetime):
            pub_dt = pub.replace(tzinfo=datetime.timezone.utc) if pub.tzinfo is None else pub
        else:
            pub_dt = datetime.datetime.min.replace(tzinfo=datetime.timezone.utc)
        return (tier, -pub_dt.timestamp())
        
    sorted_cluster = sorted(cluster, key=sort_key)
    rep = sorted_cluster[0].copy()
    rep['sources_count'] = len(cluster)
    return rep
