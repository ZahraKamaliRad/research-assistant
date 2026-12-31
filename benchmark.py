"""Read numeric benchmark columns with their surrounding labels intact."""
import re

import pymupdf

METRIC = re.compile(r"pass@\d+|accuracy|precision|recall|f1|auc|bleu|rouge(?:-\w+)?", re.I)
NUMBER = re.compile(r"(?:\d+(?:\.\d+)?%?|[-–—])")
SCORE = re.compile(r"\b(?:score|scores|metric|performance|results?|accuracy|percentage|percent|rate)\b", re.I)


def table_lines(page):
    """Preserve words at the same vertical position, even in borderless tables."""
    lines = []
    for x, y, right, _, word, *_ in sorted(page.get_text("words"), key=lambda item: item[1]):
        if not lines or y - lines[-1][0] > 1.8:
            lines.append((y, []))
        lines[-1][1].append(((x + right) / 2, word))
    return [(y, sorted(words)) for y, words in lines]


def read_column(lines, start, center, width, left_edge, first_score, size_column):
    rows = []
    labels = []
    for y, words in lines[start:]:
        if rows and y - rows[-1][0] > 28:
            break
        values = [(x, text) for x, text in words if abs(x - center) < width and NUMBER.fullmatch(text)]
        left = [text for x, text in words if left_edge <= x < first_score]
        if not values or (size_column and not left):
            if not left:
                continue
            if rows and len(left) <= 5 and not NUMBER.fullmatch(left[0]) and not re.fullmatch(r"\d+[BM]", left[-1]):
                labels.append((y, " ".join(left)))
            elif rows:
                break
            continue
        if not left or len(left) > 8:
            if rows:
                break
            continue
        value = min(values, key=lambda item: abs(item[0] - center))[1]
        rows.append((y, " ".join(left).rstrip(" -"), value))
    if len(rows) < 2:
        return []
    # In some PDFs the family label is vertically centered across several size rows.
    output = []
    # A label immediately beside a value belongs to that row only. Other
    # labels are centered vertically over a group of model sizes.
    inline = {}
    for y, label in labels:
        nearest = min(rows, key=lambda row: abs(row[0] - y))
        if abs(nearest[0] - y) <= 3:
            inline[nearest[0]] = label
    groups = [(y, label) for y, label in labels if label not in inline.values()]
    for y, label, value in rows:
        if y in inline:
            label = inline[y] + " " + label
        elif groups and re.fullmatch(r"\d+(?:\.\d+)?[BM]", label, re.I):
            family = min(groups, key=lambda item: abs(item[0] - y))[1]
            label = family + " " + label
        if value not in ("-", "–", "—"):
            output.append({"label": label, "value": value})
    return output


def benchmark_column(data, query):
    """Find a requested table heading and keep explicit metrics separate from unspecified ones."""
    metric = METRIC.search(query)
    if not metric and not SCORE.search(query):
        return None
    requested = metric.group().lower() if metric else None
    keywords = set(re.findall(r"[a-z][a-z0-9_-]{2,}", query.lower()))
    keywords -= {"the", "what", "how", "was", "were", "and", "for", "each", "paper", "model",
                 "compare", "score", "scores", "results", "performance", "benchmark", "reported"}
    best = None
    with pymupdf.open(stream=data, filetype="pdf") as pdf:
        for page in pdf:
            lines = table_lines(page)
            for i, (y, words) in enumerate(lines):
                for center, title in words:
                    if title.lower().strip(":,") not in keywords:
                        continue
                    if not any(abs(x - center) > 25 for x, _ in words):
                        continue
                    headers = []
                    left_edge = words[0][0] - 25
                    if i + 1 < len(lines) and lines[i + 1][0] - y < 22:
                        headers = [(x, word) for x, word in lines[i + 1][1] if METRIC.fullmatch(word)]
                    if headers:
                        # Assign subheadings to the nearest parent heading.
                        parents = [(x, word) for x, word in words if word.lower() not in ("model", "size", "benchmark")]
                        if not parents:
                            continue
                        columns = [(x, word) for x, word in headers
                                   if min(parents, key=lambda item: abs(x - item[0]))[0] == center]
                        if not columns:
                            continue
                        matches = [(x, name) for x, name in columns if name.lower() == requested]
                        if requested and not matches:
                            continue
                        if not requested and len(columns) > 1:
                            return {"page": page.number + 1, "heading": title, "metric": None,
                                    "choices": [name for _, name in columns], "values": []}
                        center, label = (matches or columns)[0]
                        width = min((abs(x - center) / 2 for x, _ in headers if x != center), default=22)
                        first_score = headers[0][0] - 18
                    else:
                        label = title if METRIC.fullmatch(title) else None
                        width = min((abs(x - center) / 2 for x, _ in words if x != center), default=22)
                        first_score = words[1][0] - 24
                    values = read_column(lines, i + 1 + bool(headers), center, min(width, 24),
                                         left_edge, first_score, bool(headers))
                    if not values or not any("%" in item["value"] for item in values):
                        continue
                    candidate = {"page": page.number + 1, "heading": title, "metric": label,
                                 "choices": [], "values": values}
                    # Prefer the main model comparison over ablations with more rows.
                    model_table = any(word.lower() == "model" for _, word in words)
                    extra_columns = sum(x < center for x, _ in words) if headers else 0
                    rank = (bool(label), model_table, -extra_columns, len(values))
                    if best is None or rank > best_rank:
                        best = candidate
                        best_rank = rank
    return best

