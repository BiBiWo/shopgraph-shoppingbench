import json

from shopgraph.evaluation.report import failure_reasons, summarize, write_comparison_report


def test_summary_classifies_operational_failures():
    traces = [
        {
            "status": "failure",
            "selected_product_ids": [],
            "actions": [],
            "step_count": 3,
            "repeat_count": 0,
        },
        {
            "status": "success",
            "agent_completed": True,
            "gold_match": False,
            "selected_product_ids": ["p1"],
            "actions": [
                {"tool": "find_product", "result": []},
                {"tool": "view_product_information", "result": []},
            ],
            "verification": {"valid": True},
            "step_count": 2,
            "repeat_count": 0,
        },
    ]
    summary = summarize(traces)
    assert summary["tasks"] == 2
    assert summary["selection_rate"] == 0.5
    assert summary["agent_completion_rate"] == 0.5
    assert summary["verified_rate"] == 1.0
    assert summary["gold_match_rate"] == 0.0
    assert summary["official_success_rate"] is None
    assert "no_search" in failure_reasons(traces[0])


def test_report_writes_html_and_json(tmp_path):
    trace = tmp_path / "react.jsonl"
    trace.write_text(
        json.dumps({"status": "finished", "selected_product_ids": [], "actions": []}) + "\n"
    )
    output = tmp_path / "comparison.html"
    summary = write_comparison_report({"react": trace}, output)
    assert summary["react"]["tasks"] == 1
    assert "ShopGraph experiment comparison" in output.read_text()
    assert output.with_suffix(".json").is_file()


def test_load_jsonl_preserves_unicode_line_separator_inside_string(tmp_path):
    from shopgraph.evaluation.report import load_jsonl

    path = tmp_path / "unicode.jsonl"
    path.write_text(json.dumps({"query": "left\u2028right"}, ensure_ascii=False) + "\n")

    assert load_jsonl(path) == [{"query": "left\u2028right"}]
