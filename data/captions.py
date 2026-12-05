"""Caption cleaning: PE-Video descriptions and captions lose their boilerplate, Pika prompts lose their command flags; both end as short plain English."""

import html
import re

MAX_WORDS = 48
LEAD = re.compile(
    r"^\s*(in (the|this) (video|clip|scene),?\s*|(the|this) (video|clip|scene|footage) "
    r"(shows|features|depicts|captures|displays|presents|showcases|begins with|starts with|opens with|is about|is of|focuses on)\s*)",
    re.I)
META = re.compile(r"\b(the|this) (video|clip|footage|scene) (is|appears|seems|was|has|ends|concludes|then|also|likely|provides|gives)\b|"
                  r"\b(overall|in conclusion|in summary)\b", re.I)
PIKA_FLAG = re.compile(r"\s-{1,2}(ar|motion|gs|fps|camera|neg|seed|w|h|frames|s|c|v|q|style|no|niji|aspect)\b.*$", re.I | re.S)
URL = re.compile(r"(https?://\S+|www\.\S+|<[^>]+>)")
SPACE = re.compile(r"\s+")
SENTENCE = re.compile(r"(?<=[.!?])\s+")
NSFW_LIMITS = {"toxicity": 0.2, "obscene": 0.1, "identity_attack": 0.1, "insult": 0.15, "threat": 0.1,
               "sexual_explicit": 0.02}
BLOCK = re.compile(r"\b(nude|naked|nsfw|sexy|sex|porn|erotic|lingerie|bikini|boobs?|breasts?|gore|blood|bloody|corpse|"
                   r"kill(ing|ed|s)?|murder|suicide|rape|nazi|hitler)\b", re.I)


def squeeze(text):
    return SPACE.sub(" ", text).strip(" \t\n\r\"'")


def cap_words(text, limit=MAX_WORDS):
    words = text.split(" ")
    return text if len(words) <= limit else " ".join(words[:limit])


def english(text):
    if not text:
        return False
    plain = sum(1 for ch in text if ch.isascii())
    return plain / len(text) > 0.95 and sum(ch.isalpha() for ch in text) >= 6


def clean_caption(text, sentences=2):
    text = squeeze(html.unescape(str(text or "")))
    out = []
    for part in SENTENCE.split(text):
        part = LEAD.sub("", part).strip()
        if not part or META.search(part):
            continue
        out.append(part[0].upper() + part[1:])
        if len(out) == sentences:
            break
    return cap_words(squeeze(" ".join(out)))


def clean_title(text):
    text = squeeze(URL.sub(" ", html.unescape(str(text or ""))))
    return cap_words(text, 32)


def pe_texts(row):
    texts = []
    caption = clean_caption(row.get("human_caption") or row.get("model_caption"))
    title = clean_title(row.get("description"))
    for t in (caption, title):
        if english(t) and len(t.split()) >= 3 and t not in texts and not BLOCK.search(t):
            texts.append(t)
    return texts


def pika_text(prompt):
    text = html.unescape(str(prompt or ""))
    text = re.sub(r"\b(image|attachment|message)\s*:\s*(https?://\S+)?", " ", text, flags=re.I)
    text = URL.sub(" ", text)
    text = re.sub(r"^\s*(/create|/animate)?\s*((prompt|promt)\s*:)?\s*", "", text, flags=re.I)
    text = cap_words(squeeze(PIKA_FLAG.sub("", " " + text)))
    if not english(text) or len(text.split()) < 2 or BLOCK.search(text):
        return ""
    return text


def pika_safe(row):
    try:
        return all(float(row[k]) < v for k, v in NSFW_LIMITS.items())
    except (KeyError, TypeError, ValueError):
        return False
