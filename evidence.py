"""Extract short answers only when the requested fact is supported by a sentence."""
import re

COUNT = re.compile(r"\bhow many\s+([^?]+)", re.I)
LENGTH = re.compile(r"\b(?:sequence|context|window) length\b", re.I)
ORIGIN = re.compile(r"\b(?:base|underlying|parent) model\b.*\b(?:initializ\w*|based|built|derived)\b", re.I)
ORIGIN_NAME = re.compile(
    r"\b(?:initialized (?:with|from)|built on top of|based on|derived from)\s+"
    r"(?P<name>[A-Z][\w-]*(?: (?:[A-Z][\w-]*|\d+(?:\.\d+)?)){0,3})\b"
)
NUMBER = r"(?:\d+(?:,\d{3})*(?:\.\d+)?|one|two|three|four|five|six|seven|eight|nine|ten)"
SCALE = r"(?:\s*(?:thousand|million|billion|trillion|[KMBT]))?"
MEASURE = re.compile(r"\b(?:average|mean|median|exact|total|annual|purchase)\s+(?:\w+\s+)?"
                     r"(age|salary|price|cost|income|weight|height|duration|distance|revenue)\b", re.I)
STOP = set("the what which how many a an on in of for to was were is are used does do did and "
           "that with from by each model models team benchmark number".split())


def terms(text):
    return {re.sub(r"ized$", "ize", word.rstrip("s")) for word in re.findall(r"[\w]+(?:[-.][\w]+)*", text.lower())
            if word not in STOP}


def count_unit(query):
    match = COUNT.search(query)
    if not match:
        return None
    subject = re.split(r"\b(?:is|are|was|were|does|do|did|have|has|had|can|will|would|could|"
                       r"completed|passed|participated|took|received|attended|joined|responded|"
                       r"in|of|for|to|at|from|on|by|with|that|who)\b", match[1], maxsplit=1)[0]
    nouns = re.findall(r"\b[a-z]+s\b", subject.lower())
    return nouns[-1] if nouns else None


def extract_fact(query, pages):
    """Return (answer, source) for a supported fact, or None for ordinary RAG."""
    unit = count_unit(query)
    length = LENGTH.search(query)
    origin = ORIGIN.search(query)
    measure = MEASURE.search(query)
    if not (unit or length or origin or measure):
        return None
    query_terms = terms(query)
    qualifiers = {w for w in query_terms if re.fullmatch(r"v?\d+(?:\.\d+)?[bmt]?", w)}
    if length:
        unit = "tokens"
    if unit:
        pattern = re.compile(rf"(?<![\w.,])(?P<value>{NUMBER}{SCALE})\s+"
                             rf"(?:[a-z-]+\s+){{0,2}}?{re.escape(unit)}\b", re.I)
    elif measure:
        pattern = re.compile(rf"\b{measure[1]}\b[^.!?]{{0,40}}?(?P<value>[$£€]?{NUMBER}{SCALE})\b", re.I)
    else:
        pattern = ORIGIN_NAME
    candidates = []
    for page in pages:
        for sentence in re.split(r"(?<=[.!?])\s+", page["content"]):
            if len(sentence) > 1400:
                continue
            for match in pattern.finditer(sentence):
                value = match["name"] if origin else match["value"]
                if unit:
                    value += " " + unit
                before = sentence[:match.start()]
                after = sentence[match.end():]
                if length and not re.search(r"\b(?:sequences?|context|window|length)\b", before[-100:], re.I):
                    continue
                # A shared noun may be omitted in a second count, as in
                # "12 tasks in group A and 18 in group B".
                if unit and not length:
                    pair = re.match(rf"\s+(?:in|for|of)\s+([\w-]+)\s+and\s+({NUMBER})\s+"
                                    rf"(?:{unit}\s+)?(?:in\s+|for\s+)?([\w-]+)", after, re.I)
                    if pair and pair[3].lower() in query_terms:
                        value = pair[2] + " " + unit
                context = terms(before[-130:] + " " + after[:80])
                overlap = query_terms & context
                if unit and not length and query_terms - {unit.rstrip("s")} and not overlap:
                    continue
                if measure and not overlap:
                    continue
                # Keep model versions and sizes attached to the closest quantity.
                universal = re.search(r"\ball\b.{0,60}\bmodels\b", before, re.I)
                if qualifiers and not (qualifiers & terms(before[-85:])) and not universal:
                    continue
                if unit and re.search(r"\d+\s+(?:to|and)\s*$", before):
                    continue
                score = len(overlap) + 0.25 * len(terms(sentence) & query_terms)
                if re.search(r"\b(?:specializ\w*|train\w*)\s+on\s*$", before, re.I):
                    score += 1
                score += 2 * len(qualifiers & terms(before[-45:]))
                if re.search(r"\b(?:except|up from|rather than|instead of)\b", before[-45:], re.I):
                    score -= 2
                if origin and not re.search(r"\bmodels?\b", sentence, re.I):
                    continue
                if origin and match[0].startswith("initialized") and "initialize" in query_terms:
                    score += 4
                elif origin and match[0].startswith("built on top"):
                    score += 2
                if origin and re.search(r"\b(?:applications|tools|systems)\b", before[-65:], re.I):
                    score -= 2
                if unit and "additional" in query_terms and re.search(
                    r"\b(?:extra|additional|further)\b", before[-65:] + match[0], re.I
                ):
                    score += 2
                candidates.append((score, value, {**page, "content": sentence.strip()}))
    if not candidates:
        return "", None
    _, answer, source = max(candidates, key=lambda item: item[0])
    return answer, source
