from __future__ import annotations

from typing import Any, Dict


def to_markdown(result: Dict[str, Any]) -> str:
    lines = []
    lines.append("# PdM Synthetic Data Evaluation Report")
    lines.append("")
    lines.append(f"**Total Score:** {result['total_score']:.3f}")
    lines.append("")
    lines.append("## Module Scores")
    lines.append("")
    for m, payload in result["modules"].items():
        lines.append(f"- **{m}**: {payload['score']:.3f}")
    lines.append("")
    lines.append("## Metric Details")
    for m, payload in result["modules"].items():
        lines.append("")
        lines.append(f"### {m}")
        for mr in payload["metrics"]:
            lines.append(f"- {mr['name']}: score={mr['score']:.3f}, raw={mr['raw']:.6g}")
    lines.append("")
    return "\n".join(lines)
