from swarmlab.judge import f1, is_correct
from swarmlab.metrics import summarize


def test_exact_and_normalised():
    assert is_correct("The Eiffel Tower.", ["Eiffel Tower"])
    assert is_correct("Paris, France", ["Paris"])
    assert not is_correct("Parisian", ["Paris"])


def test_yes_no_needs_exact_match():
    assert is_correct("Yes.", ["yes"])
    assert not is_correct("yes, no doubt", ["no"])
    assert not is_correct("No, but yes in 1990", ["yes"])


def test_f1():
    assert f1("Barack Obama", ["Obama"]) == 2 * 0.5 / 1.5
    assert f1("nothing", ["Obama"]) == 0.0


def test_summary_cost():
    rows = [
        {"type": "two_hop", "correct": True, "f1": 1.0, "queen_prompt_tokens": 1000,
         "total_compute_seconds": 1800, "source_tokens": 1000, "storage_bytes": 500},
        {"type": "two_hop", "correct": False, "f1": 0.0, "queen_prompt_tokens": 1000,
         "total_compute_seconds": 1800, "source_tokens": 1000, "storage_bytes": 500},
    ]
    s = summarize(rows, usd_per_compute_hour=0.2)[-1]
    assert s["answer_accuracy"] == 0.5
    assert s["cost_per_correct_answer_usd"] == 0.2      # 1 hour of compute, 1 correct
    assert s["queen_tokens_per_correct_answer"] == 2000
    assert s["storage_bytes_per_source_token"] == 0.5
