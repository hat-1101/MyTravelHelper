"""MyTravelHelper - core NLP logic using free local Hugging Face models (CPU)."""
from functools import lru_cache
import re
from transformers import pipeline

SENTIMENT_MODEL = "cardiffnlp/twitter-roberta-base-sentiment-latest"
ZEROSHOT_MODEL = "cross-encoder/nli-deberta-v3-xsmall"
NER_MODEL = "dslim/bert-base-NER"

ASPECTS = [
    "price",
    "service",
    "rooms",
    "food",
    "location",
    "transportation",
    "cleanliness",
]

TOPICS = [
    "food",
    "accommodation",
    "price",
    "transportation",
    "service",
    "scenery",
    "safety",
]

INTENTS = [
    "find a hotel",
    "book a tour",
    "ask for directions",
    "find a restaurant",
    "book a flight",
    "ask about weather",
]

_TIME_RE = re.compile(
    r"\b("
    r"\d{1,2}(:\d{2})?\s?(am|pm)\b|"
    r"today|tonight|tomorrow|yesterday|"
    r"(?:this|next)\s+(?:week|weekend|month|morning|afternoon|evening|"
    r"mon|tues|wednes|thurs|fri|satur|sun)(?:day)?|"
    r"(?:mon|tues|wednes|thurs|fri|satur|sun)day|"
    r"\d{4}-\d{1,2}-\d{1,2}|"
    r"\d{1,2}/\d{1,2}(?:/\d{2,4})?|"
    r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+\d{1,2}(?:st|nd|rd|th)?|"
    r"\d{1,2}(?:st|nd|rd|th)?\s+(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?|"
    r"(?:for|in)\s+\d+\s+(?:day|days|night|nights|week|weeks|hour|hours)"
    r")\b",
    re.IGNORECASE,
)

_CLAUSE_SPLIT_RE = re.compile(
    r"(?<=[.!?])\s+|[\n;]+|,?\s+\b(?:but|however|although|though|whereas)\b\s+",
    re.IGNORECASE,
)


@lru_cache(maxsize=None)
def get_sentiment():
    """Load and cache the local text-classification sentiment pipeline."""
    return pipeline("text-classification", model=SENTIMENT_MODEL, top_k=None)


@lru_cache(maxsize=None)
def get_zeroshot():
    """Load and cache the local zero-shot-classification pipeline."""
    return pipeline("zero-shot-classification", model=ZEROSHOT_MODEL)


@lru_cache(maxsize=None)
def get_ner():
    """Load and cache the local token-classification (NER) pipeline."""
    return pipeline(
        "token-classification",
        model=NER_MODEL,
        aggregation_strategy="simple",
    )


def split_clauses(text):
    """Split text into sentences and contrastive clauses for finer aspect analysis."""
    return [c.strip(" ,") for c in _CLAUSE_SPLIT_RE.split(text) if c.strip(" ,")]


def analyze_sentiment(text):
    """Analyze overall sentiment -> {'label', 'score', 'all_scores'}."""
    raw = get_sentiment()(text, truncation=True)
    items = raw[0] if raw and isinstance(raw[0], list) else raw
    all_scores = {item["label"].lower(): float(item["score"]) for item in items}
    best_label = max(all_scores, key=all_scores.get)
    return {
        "label": best_label,
        "score": all_scores[best_label],
        "all_scores": all_scores,
    }


def aspect_sentiment(text, aspects=ASPECTS, threshold=0.65, max_aspects_per_clause=2):
    """Aspect-based sentiment: split into clauses, detect relevant aspects, and aggregate sentiment."""
    zs = get_zeroshot()
    acc = {}
    for clause in split_clauses(text):
        z = zs(
            clause,
            aspects,
            multi_label=True,
            hypothesis_template="This text is about {}.",
        )
        matched = [
            (lbl, float(sc))
            for lbl, sc in zip(z["labels"], z["scores"])
            if sc >= threshold
        ][:max_aspects_per_clause]
        if not matched:
            continue
        sent = analyze_sentiment(clause)
        for aspect_label, aspect_score in matched:
            entry = acc.setdefault(
                aspect_label,
                {"label_scores": {}, "label_counts": {}, "aspect_score": 0.0, "sentences": []},
            )
            lbl = sent["label"]
            entry["label_scores"][lbl] = entry["label_scores"].get(lbl, 0.0) + sent["score"]
            entry["label_counts"][lbl] = entry["label_counts"].get(lbl, 0) + 1
            entry["aspect_score"] = max(entry["aspect_score"], aspect_score)
            if clause not in entry["sentences"]:
                entry["sentences"].append(clause)

    result = {}
    for aspect_label, info in acc.items():
        best_label = max(info["label_scores"], key=info["label_scores"].get)
        avg_conf = info["label_scores"][best_label] / info["label_counts"][best_label]
        result[aspect_label] = {
            "label": best_label,
            "score": round(avg_conf, 4),
            "aspect_score": round(info["aspect_score"], 4),
            "sentences": info["sentences"],
        }
    return result


def detect_topics(text, topics=TOPICS, threshold=0.6):
    """Multi-label topic detection across full text and clauses -> sorted list of (topic, score)."""
    zs = get_zeroshot()
    segments = [text]
    clauses = split_clauses(text)
    if len(clauses) > 1:
        segments.extend(clauses)

    best_scores = {t: 0.0 for t in topics}
    for seg in segments:
        z = zs(
            seg,
            topics,
            multi_label=True,
            hypothesis_template="This review mentions {}.",
        )
        for lbl, sc in zip(z["labels"], z["scores"]):
            if float(sc) > best_scores[lbl]:
                best_scores[lbl] = float(sc)

    detected = [(lbl, round(sc, 4)) for lbl, sc in best_scores.items() if sc >= threshold]
    detected.sort(key=lambda item: item[1], reverse=True)
    return detected


def classify_intent(text, intents=INTENTS):
    """Classify the primary intent of a user request -> {'intent', 'score', 'top_intents'}."""
    z = get_zeroshot()(
        text,
        intents,
        hypothesis_template="The user wants to {}.",
    )
    top_intents = [(lbl, float(sc)) for lbl, sc in zip(z["labels"][:3], z["scores"][:3])]
    return {
        "intent": z["labels"][0],
        "score": float(z["scores"][0]),
        "top_intents": top_intents,
    }


def extract_entities(text, min_score=0.5):
    """Extract named entities (LOC/PER/ORG/MISC via NER) and TIME/DATE expressions (via regex)."""
    entities = []
    for e in get_ner()(text):
        score = float(e["score"])
        word = e["word"].strip()
        if score < min_score or word.startswith("##"):
            continue
        start = e.get("start")
        end = e.get("end")
        span_text = text[start:end].strip() if start is not None and end is not None else word
        entities.append(
            {
                "type": e["entity_group"],
                "text": span_text or word,
                "score": round(score, 4),
                "_pos": start if start is not None else 0,
            }
        )

    for m in _TIME_RE.finditer(text):
        entities.append(
            {
                "type": "TIME",
                "text": m.group(0).strip(),
                "score": 1.0,
                "_pos": m.start(),
            }
        )

    entities.sort(key=lambda item: item["_pos"])
    for item in entities:
        item.pop("_pos", None)
    return entities


def understand_request(text, intents=INTENTS):
    """Run intent classification and entity extraction on a travel request."""
    return {**classify_intent(text, intents=intents), "entities": extract_entities(text)}
