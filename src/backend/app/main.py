
import os
from functools import lru_cache
import pandas as pd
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

from fastapi import HTTPException, Query
from pydantic import BaseModel, Field
from src.backend.app.copilot import build_operational_evidence
from src.backend.app.copilot_explanation import explain_operational_evidence
from src.backend.app.regional import build_regional_cross_store
from src.backend.app.sla_prediction import (
    PROJECT_TIMEZONE,
    build_sla_risk_intelligence,
)
from src.backend.app.frontline_assistant import (
    FrontlineAssistantContextUnavailableError,
    FrontlineAssistantNotFoundError,
    FrontlineAssistantValidationError,
    build_frontline_context,
)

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


class CopilotAnalysisRequest(BaseModel):
    scope: Literal["network", "store", "order", "exception"]
    scope_id: str | None = None


class FrontlineAssistantRequest(BaseModel):
    role: Literal[
        "picker",
        "packer",
        "delivery_rider",
        "store_manager",
        "fulfillment_manager",
    ]
    scope: Literal["order", "exception", "store"]
    scope_id: str = Field(min_length=1)
    question: str = Field(min_length=3, max_length=1000)


app = FastAPI(
    title="MacroOps AI API",
    description="Fulfillment and Last-Mile Operations Intelligence Platform",
    version="1.0.0",
)


# Allow the React frontend to communicate with this backend.
localhost_origins = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
]
configured_origins = [
    origin.strip()
    for origin in os.getenv("ALLOWED_ORIGINS", "").split(",")
    if origin.strip()
]
if any("*" in origin for origin in configured_origins):
    raise ValueError("ALLOWED_ORIGINS must not contain wildcard origins.")

allowed_origins = list(dict.fromkeys(
    [*localhost_origins, *configured_origins]
))

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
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


@app.post("/api/copilot/analyze")
def analyze_copilot(request: CopilotAnalysisRequest):
    if request.scope == "network" and request.scope_id is not None:
        raise HTTPException(
            status_code=422,
            detail="scope_id must be omitted for network scope",
        )
    if request.scope != "network" and (
        request.scope_id is None or not request.scope_id.strip()
    ):
        raise HTTPException(
            status_code=422,
            detail=f"scope_id is required for {request.scope} scope",
        )

    datasets = get_datasets()
    scope_identifier = {
        "store": ("stores", "store_id"),
        "order": ("orders", "order_id"),
        "exception": ("exceptions", "exception_id"),
    }.get(request.scope)
    if scope_identifier is not None:
        dataset_name, id_column = scope_identifier
        if dataset_name not in datasets:
            raise HTTPException(
                status_code=500,
                detail=(
                    f"Required dataset '{dataset_name}' is unavailable; "
                    f"cannot validate {request.scope} scope ID."
                ),
            )

        dataset = datasets[dataset_name]
        if not isinstance(dataset, pd.DataFrame):
            raise HTTPException(
                status_code=500,
                detail=(
                    f"Required dataset '{dataset_name}' is not a valid "
                    f"tabular dataset; cannot validate {request.scope} scope ID."
                ),
            )
        if id_column not in dataset.columns:
            raise HTTPException(
                status_code=500,
                detail=(
                    f"Dataset '{dataset_name}' is missing required "
                    f"identifier column '{id_column}'."
                ),
            )

        if request.scope_id is None:
            raise HTTPException(
                status_code=422,
                detail=f"scope_id is required for {request.scope} scope",
            )
        normalized_ids = (
            dataset[id_column]
            .astype("string")
            .str.strip()
            .str.casefold()
        )
        if not normalized_ids.eq(
            request.scope_id.strip().casefold()
        ).fillna(False).any():
            raise HTTPException(
                status_code=404,
                detail=(
                    f"No matching {request.scope} record was found "
                    f"for scope_id '{request.scope_id}'"
                ),
            )

    result = build_operational_evidence(
        scope=request.scope,
        scope_id=request.scope_id,
        datasets=datasets,
    )

    return result


@app.post("/api/copilot/explain")
def explain_copilot(request: CopilotAnalysisRequest):
    if request.scope == "network" and request.scope_id is not None:
        raise HTTPException(
            status_code=422,
            detail="scope_id must be omitted for network scope",
        )
    if request.scope != "network" and (
        request.scope_id is None or not request.scope_id.strip()
    ):
        raise HTTPException(
            status_code=422,
            detail=f"scope_id is required for {request.scope} scope",
        )

    datasets = get_datasets()
    scope_identifier = {
        "store": ("stores", "store_id"),
        "order": ("orders", "order_id"),
        "exception": ("exceptions", "exception_id"),
    }.get(request.scope)
    if scope_identifier is not None:
        dataset_name, id_column = scope_identifier
        if dataset_name not in datasets:
            raise HTTPException(
                status_code=500,
                detail=(
                    f"Required dataset '{dataset_name}' is unavailable; "
                    f"cannot validate {request.scope} scope ID."
                ),
            )
        dataset = datasets[dataset_name]
        if not isinstance(dataset, pd.DataFrame):
            raise HTTPException(
                status_code=500,
                detail=(
                    f"Required dataset '{dataset_name}' is not a valid "
                    f"tabular dataset; cannot validate {request.scope} scope ID."
                ),
            )
        if id_column not in dataset.columns:
            raise HTTPException(
                status_code=500,
                detail=(
                    f"Dataset '{dataset_name}' is missing required "
                    f"identifier column '{id_column}'."
                ),
            )
        normalized_ids = (
            dataset[id_column]
            .astype("string")
            .str.strip()
            .str.casefold()
        )
        if not normalized_ids.eq(
            request.scope_id.strip().casefold()
        ).fillna(False).any():
            raise HTTPException(
                status_code=404,
                detail=(
                    f"No matching {request.scope} record was found "
                    f"for scope_id '{request.scope_id}'"
                ),
            )

    evidence = build_operational_evidence(
        scope=request.scope,
        scope_id=request.scope_id,
        datasets=datasets,
    )
    return explain_operational_evidence(evidence, datasets)


@app.get("/api/stores")
def get_stores():
    """Return available store information."""
    stores = get_datasets()["stores"]

    return stores.fillna("").to_dict(orient="records")


@app.get("/api/regional/cross-store")
def regional_cross_store(
    zone: str | None = None,
    store_ids: list[str] | None = Query(default=None),
):
    return build_regional_cross_store(
        datasets=get_datasets(),
        exception_records=list_exceptions(),
        zone=zone,
        store_ids=store_ids,
    )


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


def _prediction_as_of(datasets, requested_as_of):
    if requested_as_of:
        return requested_as_of

    orders = datasets.get("orders")
    if not isinstance(orders, pd.DataFrame):
        return None
    if "order_time" not in orders.columns:
        return None

    valid_order_times = []
    for value in orders["order_time"]:
        parsed = pd.to_datetime(value, errors="coerce")
        if pd.isna(parsed):
            continue
        if parsed.tzinfo is None:
            parsed = parsed.tz_localize(PROJECT_TIMEZONE)
        else:
            parsed = parsed.tz_convert("UTC")
        valid_order_times.append(parsed)

    if not valid_order_times:
        return None
    return max(valid_order_times).tz_convert(
        PROJECT_TIMEZONE
    ).isoformat()


@app.get("/api/sla/predictions")
def sla_predictions(as_of: str | None = None):
    datasets = get_datasets()
    return build_sla_risk_intelligence(
        datasets=datasets,
        exception_records=list_exceptions(),
        as_of=_prediction_as_of(datasets, as_of),
    )


@app.post("/api/frontline/ask")
def frontline_ask(request: FrontlineAssistantRequest):
    datasets = get_datasets()
    try:
        context = build_frontline_context(
            role=request.role,
            scope=request.scope,
            scope_id=request.scope_id,
            question=request.question,
            datasets=datasets,
        )
    except FrontlineAssistantValidationError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except FrontlineAssistantNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except FrontlineAssistantContextUnavailableError as error:
        raise HTTPException(
            status_code=503,
            detail="Current operational context is unavailable.",
        ) from error

    explanation = explain_operational_evidence(
        context["operational_evidence"],
        datasets,
        role=request.role,
        question=request.question,
    )

    context_insufficiency = context["insufficient_context"]
    explanation_insufficiency = explanation.get(
        "insufficient_evidence",
        [],
    )
    merged_insufficiency = [
        *context_insufficiency,
        *explanation_insufficiency,
    ]

    return {
        "request_context": context["request_context"],
        "current_exception_state": context["current_exception_state"],
        "current_exception_records": context["current_exception_records"],
        "data_context": context["data_context"],
        "insufficient_context": merged_insufficiency,
        **{
            key: value
            for key, value in explanation.items()
            if key != "insufficient_evidence"
        },
    }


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