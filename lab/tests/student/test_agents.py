from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import CompactMemoryManager, UserProfileStore


def make_config(tmp_path: Path):
    """Build an isolated config pointing `state_dir` into `tmp_path`."""

    cfg = load_config()
    return replace(
        cfg,
        state_dir=tmp_path,
        compact_threshold_tokens=80,
        compact_keep_messages=2,
    )


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    """Verify `User.md` can be created, updated, and edited with user isolation."""

    store = UserProfileStore(tmp_path / "profiles")
    assert store.read_text("alice") == ""
    assert store.file_size("alice") == 0

    store.write_text("alice", "Tên: Alice\nNơi ở: Đà Nẵng\n")
    store.write_text("bob", "Tên: Bob\nNơi ở: Hà Nội\n")

    assert store.edit_text("alice", "Đà Nẵng", "Huế") is True
    assert "Huế" in store.read_text("alice")
    assert "Đà Nẵng" not in store.read_text("alice")
    assert store.edit_text("alice", "Không tồn tại", "X") is False
    assert "Hà Nội" in store.read_text("bob")
    assert store.file_size("alice") > 0


def test_compact_trigger(tmp_path: Path) -> None:
    """Verify long threads trigger compaction and preserve recent messages."""

    manager = CompactMemoryManager(threshold_tokens=60, keep_messages=2)
    messages = [
        "Mình tên là Minh. " + ("chi tiết " * 25),
        "Mình đang làm MLOps engineer. " + ("nội dung " * 25),
        "Tin nhắn gần nhất 1",
        "Tin nhắn gần nhất 2",
    ]
    for msg in messages:
        manager.append("thread_long", "user", msg)

    ctx = manager.context("thread_long")
    assert manager.compaction_count("thread_long") >= 1
    assert ctx["compactions"] == manager.compaction_count("thread_long")
    assert isinstance(ctx["summary"], str) and ctx["summary"].strip()
    assert ctx["messages"] == [
        {"role": "user", "content": "Tin nhắn gần nhất 1"},
        {"role": "user", "content": "Tin nhắn gần nhất 2"},
    ]


def test_cross_session_recall(tmp_path: Path) -> None:
    """Verify advanced remembers across sessions (with correction) and baseline does not."""

    cfg = make_config(tmp_path)
    base = BaselineAgent(cfg, force_offline=True)
    adv = AdvancedAgent(cfg, force_offline=True)

    base.reply("u1", "t1", "Mình tên là Minh. Mình đang sống ở Đà Nẵng.")
    base_new = base.reply("u1", "t2", "Mình tên gì và đang ở đâu?")["response"].casefold()
    assert "minh" not in base_new

    adv.reply("u1", "t1", "Mình tên là Minh. Mình đang sống ở Đà Nẵng.")
    adv.reply("u1", "t1", "Mình không còn ở Đà Nẵng, giờ chuyển sang sống ở Huế.")

    adv_restarted = AdvancedAgent(cfg, force_offline=True)
    adv_new = adv_restarted.reply("u1", "t2", "Mình tên gì và hiện tại đang ở đâu?")["response"].casefold()
    assert "minh" in adv_new
    assert "huế" in adv_new
    assert "đà nẵng" not in adv_new


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    """Compare prompt load of baseline vs advanced on a long thread."""

    cfg = make_config(tmp_path)
    base = BaselineAgent(cfg, force_offline=True)
    adv = AdvancedAgent(cfg, force_offline=True)

    for i in range(20):
        msg = f"Lượt {i}: " + ("Bối cảnh hội thoại dài để kiểm tra compact memory. " * 10)
        base.reply("u_long", "long_thread", msg)
        adv.reply("u_long", "long_thread", msg)

    assert adv.compaction_count("long_thread") > 0
    assert 0 < adv.prompt_token_usage("long_thread") < base.prompt_token_usage("long_thread")
