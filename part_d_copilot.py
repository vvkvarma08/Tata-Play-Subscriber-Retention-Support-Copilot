"""Part D runner: Client demos, classification, structured extraction, RAG, and retention briefs."""
import json
import mock_llm
from llm_client import call_llm, get_client_stats, reset_client_stats
from src.llm.ticket_classifier import run_ticket_classification
from src.llm.ticket_extractor import run_pydantic_validation_demos, run_ticket_extraction
from src.llm.rag import run_rag_evaluation
from copilot import run_all_briefs


def run_client_demos() -> dict:
    """Run the four Part D Task 1 demonstrations with mock_llm.reset() before each."""
    # Demo (a): 401 without Authorization header, 404 with wrong URL
    mock_llm.reset()
    r401 = mock_llm.post(mock_llm.URL, headers={"Content-Type": "application/json"}, json={"model": "m", "messages": [{"role": "user", "content": "hi"}]})
    r404 = mock_llm.post("https://openrouter.ai/api/v1/wrong", headers={"Authorization": "Bearer x"}, json={"model": "m", "messages": [{"role": "user", "content": "hi"}]})

    # Verify call_llm raises clearly without retrying on 401 and 404
    err_401 = None
    try:
        call_llm([{"role": "user", "content": "hi"}], headers_override={"Content-Type": "application/json"})
    except RuntimeError as exc:
        err_401 = str(exc)

    err_404 = None
    try:
        call_llm([{"role": "user", "content": "hi"}], url="https://openrouter.ai/api/v1/wrong")
    except RuntimeError as exc:
        err_404 = str(exc)

    # Demo (b): max_tokens=3 triggers finish_reason="length"
    mock_llm.reset()
    reset_client_stats()
    trunc_text = call_llm([{"role": "user", "content": "Hello"}], max_tokens=3)
    trunc_reason = get_client_stats()["last_finish_reason"]

    # Demo (c): Stateless API memory demonstration
    mock_llm.reset()
    reset_client_stats()
    no_history = call_llm([{"role": "user", "content": "What is my name?"}])
    with_history = call_llm(
        [
            {"role": "user", "content": "My name is Asha."},
            {"role": "assistant", "content": "Nice to meet you, Asha."},
            {"role": "user", "content": "What is my name?"},
        ]
    )

    # Demo (d): 30 calls trigger 3 rate limits (429), recovered in 33 total post() calls
    mock_llm.reset()
    reset_client_stats()
    for i in range(30):
        call_llm([{"role": "user", "content": f"Ping {i}"}])
    demo_d_retries = get_client_stats()["rate_limit_retries"]
    demo_d_total_posts = mock_llm._state["calls"]

    return {
        "demo_a": {
            "raw_401_status": r401.status_code,
            "raw_404_status": r404.status_code,
            "client_401_error": err_401,
            "client_404_error": err_404,
        },
        "demo_b": {"text": trunc_text, "finish_reason": trunc_reason},
        "demo_c": {"without_history": no_history, "with_history": with_history},
        "demo_d": {
            "successful_calls": 30,
            "rate_limits_recovered": demo_d_retries,
            "total_post_calls": demo_d_total_posts,
        },
    }


def main() -> None:
    """Execute all Part D tasks in order and print verification outputs."""
    print("=== PART D TASK 1: CLIENT DEMOS ===")
    print(json.dumps(run_client_demos(), indent=2))

    print("\n=== PART D TASK 2: TICKET CLASSIFICATION ===")
    print(json.dumps(run_ticket_classification("data/raw", "outputs"), indent=2))

    print("\n=== PART D TASK 3: PYDANTIC DEMOS & EXTRACTION ===")
    print("Pydantic demos:", json.dumps(run_pydantic_validation_demos(), indent=2))
    print("Extraction summary:", json.dumps(run_ticket_extraction("data/raw", "outputs"), indent=2))

    print("\n=== PART D TASK 4: RAG EVALUATION & CHUNK SIZE COMPARISON ===")
    print(json.dumps(run_rag_evaluation("data/policies", "data/raw/policy_eval.csv", "outputs"), indent=2))

    print("\n=== PART D TASK 5: RETENTION BRIEFS ===")
    print(json.dumps(run_all_briefs(), indent=2))


if __name__ == "__main__":
    main()
