from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import estimate_tokens, extract_profile_updates
from model_provider import build_chat_model


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


def _answer_from_thread_history(messages: list[dict[str, str]], query: str) -> str:
    """Answer recall-style questions using only messages from the current thread."""

    cf = query.casefold()
    is_recall = "?" in query or any(
        kw in cf
        for kw in (
            "tên gì",
            "tên mình",
            "ở đâu",
            "nơi ở",
            "nghề gì",
            "style",
            "kiểu trả lời",
            "đồ uống",
            "món ăn",
            "nuôi",
            "con gì",
            "nhắc lại",
            "quan tâm",
        )
    )
    if not is_recall:
        return "Mình đã ghi nhận chia sẻ của bạn trong phiên trò chuyện này."

    facts: dict[str, str] = {}
    for msg in messages:
        if msg.get("role") == "user":
            facts.update(extract_profile_updates(msg.get("content", "")))

    if not facts:
        return "Mình chưa có thông tin đó trong cuộc hội thoại này."

    parts: list[str] = []
    if "tên" in cf and "name" in facts:
        parts.append(f"Tên của bạn là {facts['name']}")
    if any(k in cf for k in ("ở đâu", "nơi ở", "đang ở", "sống ở", "nơi mình", "đang sống", "chỗ ở")) and "location" in facts:
        parts.append(f"nơi ở hiện tại là {facts['location']}")
    if "nghề" in cf and "profession" in facts:
        parts.append(f"nghề nghiệp là {facts['profession']}")
    if any(k in cf for k in ("style", "kiểu trả lời", "như thế nào")) and "response_style" in facts:
        parts.append(f"style trả lời là {facts['response_style']}")
    if "quan tâm" in cf and "interests" in facts:
        parts.append(f"mối quan tâm gồm {facts['interests']}")
    if "đồ uống" in cf and "favorite_drink" in facts:
        parts.append(f"đồ uống yêu thích là {facts['favorite_drink']}")
    if "món ăn" in cf and "favorite_food" in facts:
        parts.append(f"món ăn yêu thích là {facts['favorite_food']}")
    if any(k in cf for k in ("nuôi", "con gì")) and "pet" in facts:
        parts.append(f"thú cưng là {facts['pet']}")

    if not parts:
        return "Mình chưa thấy thông tin phù hợp trong cuộc hội thoại hiện tại."
    return ", ".join(parts) + "."


class BaselineAgent:
    """Agent A: within-session memory only, no persistent `User.md`."""

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        # Offline deterministic path; user_id is intentionally not used to share state across threads.
        return self._reply_offline(thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.token_usage if session else 0

    def prompt_token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.prompt_tokens_processed if session else 0

    def compaction_count(self, thread_id: str) -> int:
        return 0

    def memory_file_size(self, user_id: str) -> int:
        return 0

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        session = self.sessions.setdefault(thread_id, SessionState())
        session.messages.append({"role": "user", "content": message})

        prompt_tokens = sum(estimate_tokens(m["content"]) for m in session.messages)
        session.prompt_tokens_processed += prompt_tokens

        reply_text = _answer_from_thread_history(session.messages[:-1], message)
        session.messages.append({"role": "assistant", "content": reply_text})
        session.token_usage += estimate_tokens(message) + estimate_tokens(reply_text)

        return {
            "response": reply_text,
            "prompt_tokens": prompt_tokens,
            "mode": "offline",
        }

    def _maybe_build_langchain_agent(self):
        raise NotImplementedError
