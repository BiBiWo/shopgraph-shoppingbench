from shopgraph.evaluation.official import parse_official_metrics


def test_parse_official_metrics():
    output = """Model `shopgraph` Rollout `20` cases:
The gt rate is 0.250
The success rate is 0.400
The format score is 1.000
The shop match score(rate) is 0.750
"""
    assert parse_official_metrics(output) == {
        "gt_rate": 0.25,
        "success_rate": 0.4,
        "format_score": 1.0,
        "shop_match_score": 0.75,
    }
