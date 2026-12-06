"""Part D Task 3: Pydantic-validated structured extraction with retry and graceful degradation."""
import json
import os
from typing import Literal, Optional
import pandas as pd
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field, ValidationError

import mock_llm
from llm_client import call_llm, get_client_stats, reset_client_stats


class TicketRecord(BaseModel):
    """Validated structured schema for a customer support ticket."""

    subscriber_id: Optional[str] = None
    category: Literal["billing", "signal", "plan_change", "cancellation", "other"]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool


def run_pydantic_validation_demos() -> list[dict]:
    """Demonstrate Pydantic type coercion and ValidationError reporting on three hand-made inputs."""
    demos = []

    # 1. String "3" coerced to integer 3
    valid_rec = TicketRecord(
        subscriber_id="TP00001",
        category="billing",
        urgency="3",
        wants_refund=True,
    )
    demos.append(
        {
            "case": "urgency='3' coercion",
            "status": "valid",
            "urgency_value": valid_rec.urgency,
            "urgency_type": type(valid_rec.urgency).__name__,
        }
    )

    # 2. Out-of-range urgency=9 raises ValidationError
    try:
        TicketRecord(subscriber_id=None, category="signal", urgency=9, wants_refund=False)
    except ValidationError as exc:
        err = exc.errors()[0]
        demos.append(
            {
                "case": "urgency=9",
                "status": "ValidationError",
                "field": str(err["loc"][0]),
                "error_type": err["type"],
                "message": err["msg"],
            }
        )

    # 3. Disallowed category="refund" raises ValidationError
    try:
        TicketRecord(subscriber_id=None, category="refund", urgency=2, wants_refund=True)
    except ValidationError as exc:
        err = exc.errors()[0]
        demos.append(
            {
                "case": "category='refund'",
                "status": "ValidationError",
                "field": str(err["loc"][0]),
                "error_type": err["type"],
                "message": err["msg"],
            }
        )

    return demos


def langchain_call_llm(prompt_value) -> str:
    """Convert a LangChain PromptValue into OpenRouter-style messages and invoke call_llm."""
    role_map = {"system": "system", "human": "user", "ai": "assistant"}
    api_messages = [
        {"role": role_map[m.type], "content": m.content}
        for m in prompt_value.to_messages()
    ]
    return call_llm(api_messages)


def _classify_first_attempt_error(raw_output: str, error_text: str) -> str:
    """Categorize first-attempt extraction failure for audit reporting."""
    try:
        parsed = json.loads(raw_output)
        if isinstance(parsed, dict):
            if parsed.get("urgency") not in (1, 2, 3, 4, 5):
                return "schema_invalid_urgency"
            if parsed.get("category") not in ("billing", "signal", "plan_change", "cancellation", "other"):
                return "schema_invalid_category"
        return "schema_other"
    except Exception:
        if "unable to extract" in raw_output.lower():
            return "unreadable_ticket"
        return "invalid_json_prose"


def run_ticket_extraction(
    raw_dir: str = "data/raw",
    output_dir: str = "outputs",
) -> dict:
    """Process all 150 tickets with Pydantic validation, up to 2 retries, and manual_review fallback."""
    os.makedirs(output_dir, exist_ok=True)
    mock_llm.reset()
    reset_client_stats()

    parser = PydanticOutputParser(pydantic_object=TicketRecord)
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "TICKET EXTRACTOR. Extract structured ticket fields from the customer ticket.\n"
                "{format_instructions}",
            ),
            ("human", "{ticket_text}"),
        ]
    ).partial(format_instructions=parser.get_format_instructions())

    chain = prompt | langchain_call_llm | parser

    tickets = pd.read_csv(f"{raw_dir}/tickets.csv")
    output_path = f"{output_dir}/ticket_extractions.jsonl"

    outcomes = {
        "valid_first_attempt": 0,
        "valid_after_retry": 0,
        "manual_review": 0,
        "first_attempt_failures": 0,
        "first_attempt_breakdown": {
            "invalid_json_prose": 0,
            "unreadable_ticket": 0,
            "schema_invalid_urgency": 0,
            "schema_invalid_category": 0,
            "schema_other": 0,
        },
        "wants_refund_true": 0,
        "null_subscriber_id": 0,
    }

    lines = []
    for _, row in tickets.iterrows():
        ticket_id = row["ticket_id"]
        ticket_text = str(row["text"])

        # Prepare base messages in case retry turns are needed
        base_lc_msgs = prompt.format_prompt(ticket_text=ticket_text).to_messages()
        role_map = {"system": "system", "human": "user", "ai": "assistant"}
        conv_messages = [
            {"role": role_map[m.type], "content": m.content} for m in base_lc_msgs
        ]

        record_obj = None
        status = "manual_review"
        attempts = 0

        for attempt in range(1, 4):  # 1 initial attempt + up to 2 retries
            attempts = attempt
            try:
                if attempt == 1:
                    record_obj = chain.invoke({"ticket_text": ticket_text})
                else:
                    raw_retry_reply = call_llm(conv_messages)
                    record_obj = parser.parse(raw_retry_reply)
                status = "valid"
                break
            except OutputParserException as exc:
                bad_reply = getattr(exc, "llm_output", None) or ""
                if attempt == 1:
                    outcomes["first_attempt_failures"] += 1
                    err_kind = _classify_first_attempt_error(bad_reply, str(exc))
                    outcomes["first_attempt_breakdown"][err_kind] += 1

                if attempt < 3:
                    conv_messages.append({"role": "assistant", "content": bad_reply})
                    conv_messages.append(
                        {"role": "user", "content": f"VALIDATION ERROR: {exc}"}
                    )

        if status == "valid" and record_obj is not None:
            if attempts == 1:
                outcomes["valid_first_attempt"] += 1
            else:
                outcomes["valid_after_retry"] += 1
            if record_obj.wants_refund:
                outcomes["wants_refund_true"] += 1
            if record_obj.subscriber_id is None:
                outcomes["null_subscriber_id"] += 1
            entry = {
                "ticket_id": ticket_id,
                "status": status,
                "attempts": attempts,
                "record": json.loads(record_obj.model_dump_json()),
            }
        else:
            outcomes["manual_review"] += 1
            entry = {
                "ticket_id": ticket_id,
                "status": "manual_review",
                "attempts": attempts,
                "record": None,
            }

        lines.append(json.dumps(entry))

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    outcomes["recovered_rate_limits"] = get_client_stats()["rate_limit_retries"]
    return outcomes
