"""Part D Task 2: Prompt design and few-shot ticket classification with LangChain."""
import os
import pandas as pd
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

import mock_llm
from llm_client import call_llm, get_client_stats, reset_client_stats

VALID_LABELS = ["billing", "signal", "plan_change", "cancellation"]

WEAK_SYSTEM_PROMPT = "TICKET CLASSIFIER. Classify the ticket."

STRONG_ZERO_SHOT_PROMPT = (
    "TICKET CLASSIFIER. You are a customer support triage assistant for Tata Play. "
    "Classify the subscriber support ticket into exactly one of these four categories: "
    "billing, signal, plan_change, cancellation. "
    "Respond with only the label and nothing else. Do not create new labels."
)


def build_few_shot_system_prompt(examples_path: str = "data/raw/few_shot_examples.csv") -> str:
    """Append formatted Ticket/Label examples to the strong zero-shot system prompt."""
    examples = pd.read_csv(examples_path)
    example_lines = [
        f"Ticket: {row['text']}\nLabel: {row['label']}"
        for _, row in examples.iterrows()
    ]
    return STRONG_ZERO_SHOT_PROMPT + "\n\nExamples:\n" + "\n".join(example_lines)


def langchain_call_llm(prompt_value) -> str:
    """Convert a LangChain PromptValue into OpenRouter-style messages and invoke call_llm."""
    role_map = {"system": "system", "human": "user", "ai": "assistant"}
    api_messages = [
        {"role": role_map[m.type], "content": m.content}
        for m in prompt_value.to_messages()
    ]
    return call_llm(api_messages)


def classify_with_prompt(df_tickets: pd.DataFrame, system_prompt: str) -> tuple[list[str], int]:
    """Run all readable tickets through prompt | langchain_call_llm | StrOutputParser()."""
    mock_llm.reset()
    reset_client_stats()

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_prompt),
            ("human", "{ticket_text}"),
        ]
    )
    chain = prompt | langchain_call_llm | StrOutputParser()

    predictions = []
    for text in df_tickets["text"]:
        pred = chain.invoke({"ticket_text": text}).strip()
        predictions.append(pred)

    recovered_429 = get_client_stats()["rate_limit_retries"]
    return predictions, recovered_429


def run_ticket_classification(
    raw_dir: str = "data/raw",
    output_dir: str = "outputs",
) -> dict:
    """Evaluate weak, strong zero-shot, and few-shot prompts on the 146 readable tickets."""
    os.makedirs(output_dir, exist_ok=True)
    tickets = pd.read_csv(f"{raw_dir}/tickets.csv")
    readable = tickets[tickets["text"].astype(str).str.strip() != "..."].copy().reset_index(drop=True)

    few_shot_prompt = build_few_shot_system_prompt(f"{raw_dir}/few_shot_examples.csv")

    weak_preds, weak_429 = classify_with_prompt(readable, WEAK_SYSTEM_PROMPT)
    zero_preds, zero_429 = classify_with_prompt(readable, STRONG_ZERO_SHOT_PROMPT)
    few_preds, few_429 = classify_with_prompt(readable, few_shot_prompt)

    def summarize(preds: list[str], recovered_429: int) -> dict:
        valid_count = sum(1 for p in preds if p in VALID_LABELS)
        correct_count = sum(1 for p, t in zip(preds, readable["true_category"]) if p == t)
        return {
            "total": len(preds),
            "valid_labels": valid_count,
            "correct": correct_count,
            "accuracy_pct": round((correct_count / len(preds)) * 100.0, 2),
            "recovered_rate_limits": recovered_429,
        }

    out_df = pd.DataFrame(
        {
            "ticket_id": readable["ticket_id"],
            "true_category": readable["true_category"],
            "zero_shot": zero_preds,
            "few_shot": few_preds,
        }
    )
    out_df.to_csv(f"{output_dir}/ticket_classification.csv", index=False)

    # Identify the misclassified tickets under few-shot prompting
    readable["few_shot"] = few_preds
    mistakes = readable[readable["few_shot"] != readable["true_category"]][
        ["ticket_id", "text", "true_category", "few_shot"]
    ].to_dict(orient="records")

    return {
        "weak": summarize(weak_preds, weak_429),
        "zero_shot": summarize(zero_preds, zero_429),
        "few_shot": summarize(few_preds, few_429),
        "few_shot_mistakes": mistakes,
    }
