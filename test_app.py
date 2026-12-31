import os
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

from fastapi.testclient import TestClient


class ResearchAssistantTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        previous = os.environ.get("RESEARCH_DB")
        if previous is None:
            cls.addClassCleanup(os.environ.pop, "RESEARCH_DB", None)
        else:
            cls.addClassCleanup(os.environ.__setitem__, "RESEARCH_DB", previous)
        os.environ["RESEARCH_DB"] = str(Path(temp.name) / "test.sqlite")
        cls.enterClassContext(patch.dict(os.environ, {"LIBRARY_DB": str(Path(temp.name) / "library.sqlite")}))
        from app import app
        from workflow import answer_graph, new_state
        cls.graph = answer_graph
        cls.new_state = staticmethod(new_state)
        cls.client = TestClient(app)
        cls.addClassCleanup(cls.client.close)

    owner = {"X-User-ID": "U-002"}
    other = {"X-User-ID": "U-003"}
    query = {"query": "Find a PEP explaining typing."}

    def test_health_and_case_permissions(self):
        page = self.client.get("/")
        self.assertEqual(page.status_code, 200)
        self.assertIn("text/html", page.headers["Content-Type"])
        self.assertIn("Add documents", page.text)
        self.assertNotIn("/demo", page.text)
        self.assertEqual(self.client.get("/demo").status_code, 404)
        self.assertEqual(self.client.get("/health").json()["engine"], "SQLite")
        url = "/cases/C-001"
        self.assertEqual(self.client.get(url, headers=self.owner).status_code, 200)
        self.assertEqual(self.client.get(url, headers=self.other).status_code, 403)
        self.assertEqual(self.client.get(url, headers={"X-User-ID": "U-000"}).status_code, 200)

    def test_library_upload_and_scope(self):
        contents = b"The study enrolled 125 people. The intervention lasted eight weeks."
        files = {"file": ("paper.txt", contents)}
        url = "/library/documents"
        document = self.client.post(url, files=files).json()
        self.assertEqual(document["title"], "paper")
        self.assertTrue(self.client.post(url, files=files).json()["duplicate"])
        target = url + "/" + document["id"]
        self.assertEqual(self.client.get(target + "/content").content, contents)
        query = {"query": "How many people were enrolled in the study?",
                 "document_id": document["id"], "explain": False}
        result = self.client.post("/library/ask", json=query).json()
        self.assertEqual(result["mode"], "passages")
        self.assertIn("125 people", result["sources"][0]["content"])
        self.assertEqual(self.client.post(url, params={"replace_id": document["id"]},
                                          files={"file": ("bad.pdf", b"bad")}).status_code, 415)
        self.assertEqual(self.client.get(target + "/content").content, contents)
        self.assertEqual(self.client.delete(target).status_code, 204)
        self.assertEqual(self.client.post("/library/ask", json=query).status_code, 404)

    def test_pdf_page_numbers(self):
        import pymupdf
        with pymupdf.open() as pdf:
            for content in ["The experiment used a laboratory microscope.",
                            "The final sample contained 218 volunteers."]:
                pdf.new_page().insert_text((72, 72), content)
            data = pdf.tobytes()
        doc = self.client.post("/library/documents", files={"file": ("study.pdf", data)}).json()
        try:
            result = self.client.post("/library/ask", json={
                "query": "How many volunteers were in the final sample?",
                "document_id": doc["id"], "explain": False
            }).json()
            self.assertEqual(result["sources"][0]["page"], 2)
        finally:
            self.client.delete("/library/documents/" + doc["id"])

    def test_fact_extraction_and_missing_evidence(self):
        from evidence import extract_fact

        pages = [{"page": 1, "content": "The accuracy reached 83%. We used 12 tasks in English and 20 French."},
                 {"page": 2, "content": "The models were initialized with Atlas 3 weights."}]
        for language, count in (("English", 12), ("French", 20)):
            answer, source = extract_fact(f"How many {language} tasks were used?", pages)
            self.assertEqual(answer, f"{count} tasks")
            self.assertEqual(source["page"], 1)
        self.assertEqual(extract_fact("How many participants were enrolled?", pages), ("", None))
        answer, source = extract_fact("Which base model was used to initialize the models?", pages)
        self.assertEqual((answer, source["page"]), ("Atlas 3", 2))

    def test_compare_papers(self):
        import pymupdf
        url = "/library/documents"
        ids = []
        try:
            for name, pages in [
                ("trial", ["We conducted a randomized trial with 85 participants.",
                           "Results showed that recovery time decreased by 12%."]),
                ("survey", ["We conducted a cross-sectional survey.",
                            "Our findings showed higher satisfaction."])
            ]:
                with pymupdf.open() as pdf:
                    for text in pages:
                        pdf.new_page().insert_text((72, 72), text)
                    response = self.client.post(url, files={"file": (name + ".pdf", pdf.tobytes())})
                self.assertEqual(response.status_code, 201)
                ids.append(response.json()["id"])
            compare = "/library/compare"
            rows = self.client.post(compare, json={"document_ids": ids[::-1]}).json()
            self.assertEqual([row["id"] for row in rows], ids[::-1])
            self.assertIsNone(rows[0]["sample_size"])
            self.assertIn("survey", rows[0]["method"]["text"])
            self.assertIn("85 participants", rows[1]["sample_size"]["text"])
            self.assertEqual(rows[1]["sample_size"]["page"], 1)
            self.assertEqual(rows[1]["finding"]["page"], 2)
            self.assertIn("12%", rows[1]["finding"]["text"])
            for invalid in [[ids[0]], [ids[0], ids[0]]]:
                self.assertEqual(self.client.post(compare, json={"document_ids": invalid}).status_code, 422)
            self.assertEqual(self.client.post(compare, json={"document_ids": [ids[0], "missing"]}).status_code, 404)
        finally:
            for doc_id in ids:
                self.client.delete(url + "/" + doc_id)

    def test_model_comparison_excludes_parameters_and_references(self):
        from library import compare_passages
        rows = [
            {"page": 1, "content": "For a survey, see the related work."},
            {"page": 2, "content": "We evaluate our models on HumanEval. The benchmark contains 164 tasks."},
            {"page": 3, "content": "We train the models on 500B tokens."},
            {"page": 4, "content": "We apply this transformation with a probability of 0.9 to documents."},
            {"page": 5, "content": "For pass@10 we use temperature 0.8, N = 200, using nucleus sampling."},
        ]
        result = compare_passages(rows)
        self.assertIsNone(result["sample_size"])
        self.assertEqual(result["method"]["page"], 2)
        self.assertEqual(result["training_data"]["page"], 3)
        self.assertEqual(result["evaluation_set"]["page"], 2)

    def test_compare_by_question(self):
        import pymupdf
        url = "/library/documents"
        ids = []
        try:
            for name, value in [("alpha", "44.5%"), ("beta", "51.2%")]:
                with pymupdf.open() as pdf:
                    page = pdf.new_page()
                    for y, row in enumerate([("Benchmark", "HumanEval", "MBPP"),
                                             ("Base", value, "90%"),
                                             ("Large", "61.5%", "97%")]):
                        for x, word in zip((50, 180, 300), row):
                            page.insert_text((x, 85 + y * 18), word)
                    ids.append(self.client.post(url, files={"file": (name + ".pdf", pdf.tobytes())}).json()["id"])
            body = {"document_ids": ids, "query": "What is the HumanEval pass@1 score?"}
            rows = self.client.post("/library/compare", json=body).json()
            self.assertEqual([row["table"]["values"][0]["value"] for row in rows], ["44.5%", "51.2%"])
            self.assertTrue(all(row["table"]["metric"] is None for row in rows))
            self.assertTrue(all(row["table"]["page"] == 1 for row in rows))
            with patch("library.generate", return_value=None):
                body["query"] = "Which benchmarks are discussed?"
                rows = self.client.post("/library/compare", json=body).json()
                for row in rows:
                    self.assertTrue(row["sources"])
                    self.assertTrue(all(source["id"] == row["id"] for source in row["sources"]))
        finally:
            for doc_id in ids:
                self.client.delete(url + "/" + doc_id)

    def test_scanned_pdf(self):
        from library import OCR_DIR, read_pages
        if not (OCR_DIR / "eng.traineddata").exists():
            self.skipTest("Run tools/enable_ocr.py to install OCR data")
        scan = Path("data/01_Corpus/pdf_fixtures/scan_only_fixture.pdf")
        pages, skipped = read_pages(scan.name, scan.read_bytes())
        self.assertEqual(skipped, 0)
        self.assertEqual(pages[0][0], 1)
        self.assertIn("OCR", pages[0][1])

    def test_research_answer(self):
        response = self.client.post("/cases/C-001/answer", headers=self.owner, json=self.query)
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["correlation_id"], response.headers["X-Correlation-ID"])
        self.assertEqual(body["trace_id"], body["correlation_id"])
        self.assertEqual(body["mode"], "rag")
        self.assertTrue(body["claims"])
        self.assertEqual(body["sources"][0]["title"], "Type Hints")
        self.assertEqual(body["sources"][0]["doc_id"], "PEP-0484")
        self.assertEqual(body["explanation_status"], "off")
        from retrieval import research_records
        sources = {c["chunk_id"]: c["content"] for c in research_records}
        for claim in body["claims"]:
            self.assertEqual(claim["quote"], claim["text"])
            for source in claim["citation_ids"]:
                self.assertIn(claim["quote"], sources[source])

    def test_source_visibility(self):
        url = "/cases/C-001/sources"
        self.assertEqual(self.client.get(url, headers=self.other).status_code, 403)
        docs = self.client.get(url, headers=self.owner).json()
        ids = {row["doc_id"] for row in docs}
        self.assertEqual(len(ids), 26)
        self.assertIn("LAB-T0", ids)
        self.assertNotIn("LAB-T1", ids)
        self.assertNotIn("LAB-OLD", ids)

    def test_optional_explanation(self):
        url = "/cases/C-001/answer"
        payload = {**self.query, "explain": True}
        with patch("app.explain", return_value=None) as model:
            self.assertEqual(self.client.post(url, headers=self.other, json=payload).status_code, 403)
            model.assert_not_called()
            body = self.client.post(url, headers=self.owner, json=payload).json()
            self.assertEqual(body["explanation_status"], "unavailable")
            self.assertTrue(body["claims"])
            model.assert_called_once_with(self.query["query"], [body["sources"][0]["content"]])

    def test_denial_stops_tools(self):
        result = self.graph.invoke(self.new_state(self.query["query"], "U-003", "C-001"))
        self.assertEqual([e["step"] for e in result["trace"]], ["permission", "deny"])
        self.assertEqual(result["evidence"], [])
        self.assertEqual(result["history"], [])

    def test_invalid_requests(self):
        case = self.client.get("/cases/C-001", headers=self.owner).json()
        for headers, body, expected in [
            ({}, self.query, 401), (self.other, self.query, 403),
            (self.owner, {"query": "ab"}, 422), (self.owner, {**self.query, "extra": 1}, 422)
        ]:
            reply = self.client.post("/cases/C-001/answer", headers=headers, json=body)
            self.assertEqual(reply.status_code, expected)
            self.assertNotIn(case["summary"], reply.text)

    def test_session_replay(self):
        body = {"idempotency_key": "test-key"}
        url = "/cases/C-001/sessions"
        first = self.client.post(url, headers=self.owner, json=body)
        self.assertEqual(first.status_code, 200)
        self.assertEqual(first.json(), self.client.post(url, headers=self.owner, json=body).json())
        self.assertEqual(self.client.get(url, headers=self.owner).json(), [first.json()["session_id"]])
        other = self.client.post("/cases/C-020/sessions", headers=self.owner, json=body)
        self.assertEqual(other.status_code, 409)


if __name__ == "__main__":
    unittest.main()
