from contextlib import closing
from pathlib import Path
from uuid import uuid4
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from retrieval import db_adapter, research_records, visible_indices
from explanation import explain
from workflow import ExtractiveAnswer, answer_graph, new_state
from library import router as library_router

app = FastAPI(title="Research Assistant", version="1.0.0")
app.include_router(library_router)
adapter = db_adapter


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(Path(__file__).with_name("index.html"), media_type="text/html")


@app.middleware("http")
async def track_request(request: Request, call_next):
    request.state.correlation_id = uuid4().hex
    response = await call_next(request)
    response.headers["X-Correlation-ID"] = request.state.correlation_id
    return response

@app.exception_handler(RequestValidationError)
async def invalid_input(request, exc):
    return JSONResponse(status_code=422, content={"code": "HTTP_422",
        "message": "Invalid request parameters", "correlation_id": request.state.correlation_id})

@app.exception_handler(HTTPException)
async def api_error(request, exc):
    return JSONResponse(status_code=exc.status_code, content={"code": f"HTTP_{exc.status_code}",
        "message": exc.detail, "correlation_id": request.state.correlation_id})

def checked_case(user, case_id):
    if not user:
        raise HTTPException(401, "Unauthorized")
    case = adapter.get_case(user, case_id)
    if case is None:
        raise HTTPException(403, "Forbidden")
    return case

@app.get("/health")
def health():
    with closing(adapter.connect()) as db:
        if db.execute("SELECT 1").fetchone()[0] != 1:
            raise HTTPException(503, "Database unavailable")
        return {"status": "ok", "engine": "SQLite", "version": db.execute("SELECT sqlite_version()").fetchone()[0]}

@app.get("/cases/{case_id}")
def read_case(case_id: str, x_user_id: str | None = Header(None)):
    return checked_case(x_user_id, case_id)

@app.get("/cases/{case_id}/sessions")
def read_sessions(case_id: str, x_user_id: str | None = Header(None)):
    case = checked_case(x_user_id, case_id)
    with closing(adapter.connect()) as db:
        rows = db.execute("SELECT session_id FROM sessions WHERE case_id=? AND owner_id=?",
                          (case_id, case["owner_id"]))
        return [row["session_id"] for row in rows]

class Document(BaseModel):
    doc_id: str
    title: str
    source_url: str | None
    access: str


class Citation(Document):
    chunk_id: str
    section: str | None
    content: str


@app.get("/cases/{case_id}/sources")
def list_sources(case_id: str, x_user_id: str | None = Header(None)) -> list[Document]:
    checked_case(x_user_id, case_id)
    documents = {}
    for index in visible_indices({"user": x_user_id, "case": case_id}):
        record = research_records[index]
        if record["doc_id"] not in documents:
            documents[record["doc_id"]] = Document.model_validate(record)
    return sorted(documents.values(), key=lambda document: document.title)


class AnswerInput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    query: str = Field(min_length=3, max_length=1000)
    explain: bool = False

class AnswerOutput(ExtractiveAnswer):
    correlation_id: str
    trace_id: str
    sources: list[Citation]
    explanation: str | None = None
    explanation_status: str = "off"

@app.post("/cases/{case_id}/answer", response_model=AnswerOutput)
def answer_endpoint(case_id: str, body: AnswerInput, request: Request,
                    x_user_id: str | None = Header(None)):
    checked_case(x_user_id, case_id)
    state = new_state(body.query, x_user_id, case_id)
    state["correlation_id"] = request.state.correlation_id
    result = answer_graph.invoke(state)
    if result["route"] == "deny":
        raise HTTPException(403, "Forbidden")
    trace_id = result["trace"][0]["correlation_id"]
    cited_ids = {cid for claim in result["answer"]["claims"] for cid in claim["citation_ids"]}
    sources = [Citation.model_validate(item) for item in result["evidence"]
               if item["chunk_id"] in cited_ids]
    output = AnswerOutput(**result["answer"], sources=sources,
                          trace_id=trace_id, correlation_id=state["correlation_id"])
    if body.explain:
        output.explanation_status = "no_evidence"
        if sources:
            output.explanation = explain(body.query, [source.content for source in sources])
            output.explanation_status = "generated" if output.explanation else "unavailable"
    return output

class SessionInput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    idempotency_key: str = Field(min_length=1, max_length=128)

@app.post("/cases/{case_id}/sessions")
def create_session(case_id: str, body: SessionInput, x_user_id: str | None = Header(None)):
    case = checked_case(x_user_id, case_id)
    key = body.idempotency_key
    with closing(adapter.connect()) as db, db:
        db.execute("""INSERT INTO sessions(session_id, owner_id, case_id, idempotency_key)
                      VALUES (?, ?, ?, ?) ON CONFLICT(idempotency_key) DO NOTHING""",
                   (uuid4().hex, case["owner_id"], case_id, key))
        row = db.execute("SELECT session_id, case_id, owner_id FROM sessions WHERE idempotency_key=?",
                         (key,)).fetchone()
        if (row["case_id"], row["owner_id"]) != (case_id, case["owner_id"]):
            raise HTTPException(409, "Idempotency key conflict")
        return {"session_id": row["session_id"]}
