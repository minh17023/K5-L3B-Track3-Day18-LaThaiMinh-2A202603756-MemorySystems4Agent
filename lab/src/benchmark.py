from __future__ import annotations

import json
import tempfile
import unicodedata
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from tabulate import tabulate

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


def load_conversations(path: Path) -> list[dict[str, Any]]:
    """Read JSON conversations from disk."""

    return json.loads(path.read_text(encoding="utf-8"))


def recall_points(answer: str, expected: list[str]) -> float:
    """Return 0 / 0.5 / 1 depending on how many expected facts appear."""

    if not expected:
        return 0.0
    norm_ans = _norm(answer)
    hits = sum(1 for item in expected if _norm(item) in norm_ans)
    if hits == len(expected):
        return 1.0
    if hits > 0:
        return 0.5
    return 0.0


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Lightweight deterministic quality score in [0, 5] for offline mode.

    Formula:
    - 3.5 * recall_points(answer, expected)
    - +1.0 if len(answer.strip()) >= 12 else +0.5 (when non-empty)
    - +0.5 if answer does not fall back to an unknown/missing-info template
    """

    stripped = (answer or "").strip()
    if not stripped:
        return 0.0

    score = 3.5 * recall_points(stripped, expected)
    score += 1.0 if len(stripped) >= 12 else 0.5

    cf = _norm(stripped)
    if "chưa có thông tin" not in cf and "chưa thấy thông tin" not in cf:
        score += 0.5

    return round(min(5.0, max(0.0, score)), 2)


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    """Evaluate one agent over a list of conversations using fresh recall threads."""

    all_threads: list[str] = []
    all_users: set[str] = set()
    recalls: list[float] = []
    qualities: list[float] = []

    for conv in conversations:
        conv_id = str(conv["id"])
        user_id = str(conv["user_id"])
        all_users.add(user_id)

        train_thread = f"{conv_id}-train"
        all_threads.append(train_thread)

        for turn in conv.get("turns", []):
            agent.reply(user_id, train_thread, turn)

        for idx, rq in enumerate(conv.get("recall_questions", [])):
            recall_thread = f"{conv_id}-recall-{idx}"
            all_threads.append(recall_thread)

            res = agent.reply(user_id, recall_thread, rq["question"])
            ans = str(res.get("response", ""))
            expected = list(rq.get("expected_contains", []))

            recalls.append(recall_points(ans, expected))
            qualities.append(heuristic_quality(ans, expected))

    agent_tokens_only = sum(agent.token_usage(tid) for tid in all_threads)
    prompt_tokens_processed = sum(agent.prompt_token_usage(tid) for tid in all_threads)
    compactions = sum(agent.compaction_count(tid) for tid in all_threads)
    memory_growth_bytes = sum(agent.memory_file_size(uid) for uid in sorted(all_users))

    avg_recall = round(sum(recalls) / len(recalls), 4) if recalls else 0.0
    avg_quality = round(sum(qualities) / len(qualities), 2) if qualities else 0.0

    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=agent_tokens_only,
        prompt_tokens_processed=prompt_tokens_processed,
        recall_score=avg_recall,
        response_quality=avg_quality,
        memory_growth_bytes=memory_growth_bytes,
        compactions=compactions,
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    """Format benchmark rows as a GitHub-flavored Markdown table."""

    headers = [
        "Agent",
        "Agent tokens only",
        "Prompt tokens processed",
        "Cross-session recall",
        "Response quality",
        "Memory growth (bytes)",
        "Compactions",
    ]
    table_data = [
        [
            r.agent_name,
            r.agent_tokens_only,
            r.prompt_tokens_processed,
            f"{r.recall_score:.4f}",
            f"{r.response_quality:.2f}",
            r.memory_growth_bytes,
            r.compactions,
        ]
        for r in rows
    ]
    return tabulate(table_data, headers=headers, tablefmt="github")


def _run_suite(suite_name: str, conversations: list[dict[str, Any]], base_config) -> str:
    with tempfile.TemporaryDirectory(prefix=f"mem_bench_{suite_name}_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        base_cfg = replace(base_config, state_dir=tmp_root / "baseline")
        adv_cfg = replace(base_config, state_dir=tmp_root / "advanced")
        base_cfg.state_dir.mkdir(parents=True, exist_ok=True)
        adv_cfg.state_dir.mkdir(parents=True, exist_ok=True)

        baseline = BaselineAgent(base_cfg, force_offline=True)
        advanced = AdvancedAgent(adv_cfg, force_offline=True)

        rows = [
            run_agent_benchmark("Baseline", baseline, conversations, base_cfg),
            run_agent_benchmark("Advanced", advanced, conversations, adv_cfg),
        ]
        return format_rows(rows)


def main() -> None:
    """Run both Standard and Long-Context Stress benchmarks offline."""

    root = Path(__file__).resolve().parents[2]
    config = load_config(root)

    standard = load_conversations(root / "lab/raw-data/conversations.json")
    stress = load_conversations(root / "lab/raw-data/advanced_long_context.json")

    print("## Standard Benchmark (conversations.json)")
    print(_run_suite("standard", standard, config))
    print()
    print("## Long-Context Stress Benchmark (advanced_long_context.json)")
    print(_run_suite("stress", stress, config))


if __name__ == "__main__":
    main()
