
from functools import lru_cache
from src.backend.app.sla import get_sla_summary, get_sla_orders
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from src.backend.app.rag_engine import answer_sop_question
from src.backend.app.data_loader import (
    load_all_datasets,
    validate_datasets,
)
from src.backend.app.kpis import calculate_kpis
from typing import Literal

from fastapi import HTTPException
from pydantic import BaseModel, Field

from src.backend.app.exceptions import (
    initialize_exception_store,
    list_exceptions,
    get_exception,
    assign_exception,
    record_approval,
    resolve_exception,
)
from src.backend.app.sop_assistant import search_sop

class AssignmentRequest(BaseModel):
    assigned_to: str = Field(min_length=1, max_length=100)


class ApprovalRequest(BaseModel):
    decision: Literal["Approved", "Rejected", "Edited"]
    approver: str = Field(min_length=1, max_length=100)


class ResolutionRequest(BaseModel):
    resolution: str = Field(min_length=1, max_length=2000)

class SOPQuestionRequest(BaseModel):
    query: str = Field(min_length=3, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=20)
app = FastAPI(
    title="MacroOps AI API",
    description="Fulfillment and Last-Mile Operations Intelligence Platform",
    version="1.0.0",
)


# Allow the React frontend to communicate with this backend.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@lru_cache(maxsize=1)
def get_datasets():
    """Load and validate datasets once, then reuse them."""
    datasets = load_all_datasets()
    validate_datasets(datasets)
    return datasets

@app.on_event("startup")
def startup_event():
    initialize_exception_store(get_datasets())


@app.get("/")
def home():
    return {
        "message": "Welcome to MacroOps AI API",
        "status": "running",
    }


@app.get("/api/health")
def health_check():
    return {
        "status": "healthy",
        "service": "MacroOps AI Backend",
    }


@app.get("/api/kpis")
def get_kpis():
    """Return operational KPIs calculated from synthetic datasets."""
    datasets = get_datasets()
    return calculate_kpis(datasets)


@app.get("/api/stores")
def get_stores():
    """Return available store information."""
    stores = get_datasets()["stores"]

    return stores.fillna("").to_dict(orient="records")


@app.get("/api/sla/summary")
def sla_summary():
    return get_sla_summary(get_datasets())


@app.get("/api/sla/orders")
def sla_orders(
    status: str | None = None,
    store_id: str | None = None,
    current_stage: str | None = None,
    active_only: bool = False,
):
    return get_sla_orders(
        datasets=get_datasets(),
        status=status,
        store_id=store_id,
        current_stage=current_stage,
        active_only=active_only,
    )

def handle_exception_error(error: ValueError):
    message = str(error)

    if "not found" in message.lower():
        raise HTTPException(status_code=404, detail=message)

    raise HTTPException(status_code=400, detail=message)


@app.get("/api/exceptions")
def get_exceptions(
    category: str | None = None,
    status: str | None = None,
    store_id: str | None = None,
    order_id: str | None = None,
):
    return list_exceptions(
        category=category,
        status=status,
        store_id=store_id,
        order_id=order_id,
    )


@app.get("/api/exceptions/{exception_id}")
def get_exception_details(exception_id: str):
    try:
        return get_exception(exception_id)
    except ValueError as error:
        handle_exception_error(error)


@app.patch("/api/exceptions/{exception_id}/assign")
def assign_exception_endpoint(
    exception_id: str,
    request: AssignmentRequest,
):
    try:
        return assign_exception(
            exception_id,
            request.assigned_to,
        )
    except ValueError as error:
        handle_exception_error(error)


@app.post("/api/exceptions/{exception_id}/approval")
def approve_exception_endpoint(
    exception_id: str,
    request: ApprovalRequest,
):
    try:
        return record_approval(
            exception_id,
            request.decision,
            request.approver,
        )
    except ValueError as error:
        handle_exception_error(error)


@app.post("/api/exceptions/{exception_id}/resolve")
def resolve_exception_endpoint(
    exception_id: str,
    request: ResolutionRequest,
):
    try:
        return resolve_exception(
            exception_id,
            request.resolution,
        )
    except ValueError as error:
        handle_exception_error(error)

@app.get("/api/sop/search")
def sop_search(
    query: str,
    top_k: int = 5,
    exception_category: str | None = None,
):
    try:
        return {
            "query": query,
            "results": search_sop(
                datasets=get_datasets(),
                query=query,
                top_k=top_k,
                exception_category=exception_category,
            ),
        }
    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        )
@app.post("/api/sop/ask")
def ask_sop_question(request: SOPQuestionRequest):
    try:
        result = answer_sop_question(
            query=request.query,
            top_k=request.top_k,
        )

        return {
            "query": request.query,
            "answer": result["answer"],
            "sources": result["sources"],
        }

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        )