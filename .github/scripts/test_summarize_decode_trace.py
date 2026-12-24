"""Check the suite's per-step summary format and trace coverage."""

import pytest
from summarize_decode_trace import parse_steps, render_summary

_REPORT = """
# TTFT (Mean) ITL (Mean)
  18.123 2.200

==============================================================================
  per-step breakdown (time in ms)
==============================================================================
  step             torch-spyre       flex_rt        aiu_rt        aiu_hw  n_flex
  ------------------------------------------------------------------------------
  ttft                  18.123        15.000        12.000         8.000       2
  itl_0001               3.300         2.000         1.000         0.900       1
  itl_0002               1.100         1.000         0.800         0.600       1
"""


@pytest.mark.parametrize("unit", ["ms", "msec"])
def test_summary_uses_outermost_region_and_all_decode_steps(unit: str) -> None:
    report = _REPORT.replace("in ms)", f"in {unit})")
    assert parse_steps(report, 2) == (18.123, [3.3, 1.1])
    summary = render_summary("org/model", report, 2)
    assert "| TTFT (prefill + first token) | 18.123 ms |" in summary
    assert "| ITL median (2 token steps) | 2.200 ms |" in summary
    assert "| ITL range | 1.100–3.300 ms |" in summary


@pytest.mark.parametrize(
    ("original", "replacement", "error"),
    [
        ("in ms", "in us", "Missing per-step"),
        ("torch-spyre", "unknown", "Missing torch-spyre"),
        ("itl_0002", "itl_0003", "ordered ITL steps"),
        ("itl_0002", "itl_0001", "ordered ITL steps"),
        ("3.300", "nan", "Invalid trace step time"),
    ],
)
def test_rejects_unusable_traces(original: str, replacement: str, error: str) -> None:
    with pytest.raises(ValueError, match=error):
        parse_steps(_REPORT.replace(original, replacement), 2)
