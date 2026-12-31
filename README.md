# Research Assistant

A personal document library for asking questions about PDFs and text files. It retrieves passages locally and links the answer to the original document and page.

The service runs on CPU with a bundled SQLite database, an English sentence encoder, and a trained four-class router. It uses no external LLM or API key. An optional local Ollama model explains the cited passages.

## Run locally

Use Python 3.13 and Git LFS. Run the commands from the repository root. If you already have the complete local project folder, the model is present and you can skip `git lfs pull`.

```bash
git clone https://github.com/ZahraKamaliRad/research-assistant.git
cd research-assistant
git lfs pull
python -m venv .venv
```

On Windows, run these commands in PowerShell without activating the environment:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000
```

On macOS or Linux, run:

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Open [My library](http://127.0.0.1:8000/) and select **Add documents**. Choose an English PDF or UTF-8 text file. Select one document or **All documents**, then ask a question in English. Open a source link to view the original file at the referenced page. Use **Read the passage** to compare the answer with the text. **Start fresh** clears the previous question from follow-up context.

For scanned English PDFs, run `python tools/enable_ocr.py` once. The installer downloads and verifies the English language data from [Tesseract](https://github.com/tesseract-ocr/tessdata_fast) in `.runtime/tessdata`. PyMuPDF automatically runs OCR on image-only pages when you add a PDF. The original PDF is preserved. If a scan is already indexed with skipped pages, remove it and add it again.

The personal library stores originals, passages and vectors in `.runtime/library.sqlite` (override with `LIBRARY_DB`). Files are local to the service, not tied to an account. Run the server only on loopback. The library supports up to 20 MiB per file, 400 pages per PDF and 1.5 million text characters. Password-protected PDFs require an unlocked copy. Image-only pages require Tesseract English OCR data accessible to PyMuPDF. If OCR is unavailable the library reports skipped pages and rejects documents with no readable text.

With **Answer with local AI** enabled, the service can extract some counts, measurements and model origins directly from a cited sentence. For other questions, it sends the question, optional previous question and retrieved passages to local Ollama. Run `ollama pull qwen3:0.6b` once. With the option off or Ollama unavailable for generation, the library shows matching passages. The bundled encoder is optimized for English. Check answers against the cited passages.

### Compare papers

Enter an optional question in English to compare a specific point, for example "What is the HumanEval pass@1 score?" The service searches each paper independently. When it detects a matching numeric table, it shows the reported column and page, including any unspecified metric. Otherwise, it retrieves passages and asks local Ollama for a cited answer per paper. If Ollama is unavailable, the matching passages are shown. Clear the question to use the standard summary table.

Select **Compare**, check 2–10 documents and click **Compare**. The table shows excerpts for research methods and findings with page links for PDFs. Sample size, training data and evaluation set columns appear when a matching passage is available in at least one paper. The local matcher looks for common English research phrases in each document independently. A missing match means the matcher found no suitable sentence. Check the linked pages for context.

## Library API

The [API reference](http://127.0.0.1:8000/docs) lists available endpoints. The library stores documents locally and supports these operations.

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/library/documents` | List indexed documents |
| POST | `/library/documents` | Upload or replace a document |
| GET | `/library/documents/{file_id}/content` | Open the original document |
| DELETE | `/library/documents/{file_id}` | Remove a document from the library |
| POST | `/library/ask` | Ask a question about a document or the whole library |
| POST | `/library/compare` | Compare selected documents with an optional question |

## Personal library benchmark

On the two-paper development benchmark, the assistant answered 10 of 10 supported questions, abstained on 5 of 5 unsupported questions and passed 5 of 5 comparisons. These same questions guided changes to PDF reading order, table selection and fact extraction. Results on new papers and questions remain unmeasured.

With the service and Ollama running, upload the two PDF versions listed in [paper_questions.json](evaluation/paper_questions.json) and run `python tools/evaluate_library.py`. The script verifies the PDF hashes, issues 20 independent requests and saves a JSON report and CSV table under `.runtime/benchmark/`. The five comparison requests each produce two spreadsheet rows. The runner checks expected values and reference pages. The reference-page share measures page agreement, not whether every cited passage supports the answer. Review the saved passages to assess that separately.

## Experiments and verification

```bash
python -m unittest -v test_app
python tools/check_day3_db.py research.sqlite --output database_check.json
```

The tests use a temporary copy of the database.

Install the optional experiment dependencies with `python -m pip install -r requirements-notebook.txt`. Open [experiments.ipynb](experiments.ipynb) in VS Code or Jupyter from the project root and select the installed environment. Run all cells to reproduce the practical experiments. The notebook copies the inputs into `.workbench/` and writes its outputs there. Re-encoding the corpus and running the shorter-window comparison can take several minutes on CPU. The saved outputs are a reference run. Timing and training values can vary by machine.

| File | Contents |
| --- | --- |
| [app.py](app.py) | HTTP endpoints, validation, error envelopes and session creation |
| [library.py](library.py) | Personal PDF and text ingestion, local storage, retrieval and citations |
| [workflow.py](workflow.py) | Graph, routing, extractive answers and citation checks |
| [explanation.py](explanation.py) | Optional local explanation through Ollama |
| [database.py](database.py) | SQLite adapter and case history |
| [retrieval.py](retrieval.py) | Model verification, vector loading and access-filtered ranking |
| [data](data) | Corpus, evaluation splits, application fixtures, router training data and logs |
| [models](models) | Local encoder, model card and file hashes |
| [research.sqlite](research.sqlite) | 20 users, 120 cases, 28 documents and 1,286 embedded passages |
| [evaluation_report.json](evaluation_report.json) | Retrieval results, selection rules and limitations |
| [router_model_card.json](router_model_card.json) | Training setup, class order and router metrics |

## Results and limitations

On 24 answerable development queries, dense retrieval reached **0.958 Recall@3** and **0.889 MRR@3** at document level. Dense and hybrid tied on MRR@3. The configured tie-break selected dense. The neural router achieved **0.852 macro-F1** on 80 synthetic test requests. These are small, task-specific evaluations. The two prediction files cover 30 held-out retrieval queries whose relevance labels were unavailable.

The experimental case API uses synthetic identities. The personal library runs locally.

## Data and attribution

The 24 Python Enhancement Proposals come from the [Python PEP repository](https://github.com/python/peps). The [corpus manifest](data/01_Corpus/manifest.csv) records the source URLs, revision, licenses and SHA-256 hashes. The original source documents retain their copyright notices.

The [all-MiniLM-L6-v2 encoder](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) is distributed under [Apache-2.0](models/LICENSE-APACHE-2.0.txt). See the [bundled model card](models/embedding_model/README.md) and [model manifest](models/embedding_model_manifest.json). The application and evaluation fixtures are synthetic training data from the Day 3 bootcamp. The test marker in the event data is intentionally synthetic and used to verify redaction.
