"""Evaluate the local document API against page-level reference answers."""
import argparse
import csv
import hashlib
import json
import re
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
GOLD = ROOT / "evaluation/paper_questions.json"


def identify_papers(client, papers):
    documents = client.get("/library/documents").raise_for_status().json()
    ids = {}
    for key, paper in papers.items():
        doc = next((d for d in documents if d["title"] == paper["title"]), None)
        if not doc:
            raise ValueError(f"Upload {paper['title']} before running the benchmark.")
        data = client.get(f"/library/documents/{doc['id']}/content").raise_for_status().content
        if hashlib.sha256(data).hexdigest() != paper["sha256"]:
            raise ValueError(f"Wrong PDF version for {paper['title']}.")
        ids[key] = doc["id"]
    return ids


def score(row, expected, doc_id):
    if expected is None:
        return {"correct": row["mode"] == "no_match" and not row["sources"] and not row["answer"]}
    if "metric" in expected:
        table = row.get("table", {})
        hits = [v for v in table.get("values", []) if v["label"] == expected["label"]]
        value = hits[0]["value"] if hits else None
        page_ok = row["id"] == doc_id and table.get("page") == expected["page"]
        metric_ok = "metric" in table and table["metric"] == expected["metric"]
        return {"correct": page_ok and metric_ok and value == expected["value"],
                "value": value, "metric": table.get("metric"), "pages": [table.get("page")],
                "page_hit": page_ok}
    sources = row.get("sources", [])
    matches = [s for s in sources if s["id"] == doc_id and s["page"] == expected["page"]]
    answer = row.get("answer", "")
    return {
        "correct": row["mode"] == "answer" and bool(re.search(expected["pattern"], answer, re.I)),
        "answer": answer, "page_hit": bool(matches), "pages": [s["page"] for s in sources],
        "reference_citations": len(matches), "citations": len(sources),
    }


def evaluate(client, case, ids):
    key, query = case["paper"], case["query"]
    expected = case["expected"]
    start = time.perf_counter()
    if key == "both":
        result = client.post("/library/compare", json={"query": query, "document_ids": list(ids.values())})
        result.raise_for_status()
        rows = result.json()
        if [row["id"] for row in rows] != list(ids.values()):
            raise ValueError("Unexpected document order")
        outcomes = {k: score(row, expected[k], ids[k]) for k, row in zip(ids, rows)}
        correct = all(item["correct"] and item["page_hit"] for item in outcomes.values())
    else:
        result = client.post("/library/ask", json={"query": query, "document_id": ids[key], "explain": True})
        result.raise_for_status()
        rows = [result.json()]
        outcomes = {key: score(rows[0], expected, ids[key])}
        correct = outcomes[key]["correct"]
    return {"id": case["id"], "query": query, "expected": expected,
            "elapsed_seconds": round(time.perf_counter() - start, 3),
            "correct": correct, "outcomes": outcomes, "responses": rows}


def summary(results):
    groups = {"answerable": [], "unanswerable": [], "comparison": []}
    for item in results:
        group = "comparison" if item["id"].startswith("C") else (
            "unanswerable" if item["expected"] is None else "answerable")
        groups[group].append(item)
    answers = [next(iter(item["outcomes"].values())) for item in groups["answerable"]]
    totals = {name: {"correct": sum(row["correct"] for row in items), "total": len(items)}
              for name, items in groups.items()}
    totals["reference_page_hit"] = {"correct": sum(a.get("page_hit", False) for a in answers), "total": len(answers)}
    totals["reference_page_share"] = {"correct": sum(a.get("reference_citations", 0) for a in answers),
                                      "total": sum(a.get("citations", 0) for a in answers)}
    totals["median_seconds"] = round(statistics.median(r["elapsed_seconds"] for r in results), 3)
    return totals


def write_table(report, path):
    """Keep the spreadsheet readable without copying entire PDF passages into cells."""
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["ID", "Paper", "Question", "Expected answer", "Expected page",
                         "Actual answer", "Returned pages", "Correct", "Seconds"])
        for item in report["results"]:
            for key, outcome in item["outcomes"].items():
                target = item["expected"]
                if item["id"].startswith("C"):
                    target = target.get(key) if key in target else None
                if not target:
                    expected = "No supporting evidence"
                elif "value" in target:
                    expected = f"{target['label']}: {target['value']} ({target['metric'] or 'metric unspecified'})"
                else:
                    expected = target["answer"]
                actual = outcome.get("answer", "")
                if "value" in outcome:
                    actual = f"{outcome['value'] or 'Missing row'} ({outcome['metric'] or 'metric unspecified'})"
                if target is None and not item.get("error"):
                    actual = item["responses"][0].get("answer") or "No supporting evidence"
                if item.get("error"):
                    actual = item["error"]
                if actual.startswith(("=", "+", "-", "@")):
                    actual = "'" + actual
                writer.writerow([item["id"], key, item["query"], expected, (target or {}).get("page", ""),
                                 actual, ", ".join(map(str, outcome.get("pages", []))),
                                 outcome.get("correct", False), item["elapsed_seconds"]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--output", type=Path, default=ROOT / ".runtime/benchmark")
    args = parser.parse_args()
    gold = json.loads(GOLD.read_bytes())
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / f"paper-evaluation-{stamp}.json"
    report = {"started_utc": stamp, "reference_sha256": hashlib.sha256(GOLD.read_bytes()).hexdigest(),
              "papers": gold["papers"], "results": []}
    with httpx.Client(base_url=args.url, timeout=180, trust_env=False) as client:
        ids = identify_papers(client, gold["papers"])
        print("Report:", path)
        for case in gold["cases"]:
            start = time.perf_counter()
            try:
                row = evaluate(client, case, ids)
            except (httpx.HTTPError, ValueError, KeyError, TypeError) as error:
                row = {"id": case["id"], "query": case["query"], "expected": case["expected"],
                       "elapsed_seconds": round(time.perf_counter() - start, 3),
                       "correct": False, "error": str(error), "outcomes": {case["paper"]: {}}}
            report["results"].append(row)
            report["summary"] = summary(report["results"])
            temp = path.with_suffix(".tmp")
            temp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
            temp.replace(path)
            print(row["id"], row["correct"], row["elapsed_seconds"], row["outcomes"])
    write_table(report, path.with_suffix(".csv"))
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()

