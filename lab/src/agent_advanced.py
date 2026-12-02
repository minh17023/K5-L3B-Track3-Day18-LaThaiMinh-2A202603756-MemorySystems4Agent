from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from config import LabConfig, load_config
from memory_store import CompactMemoryManager, UserProfileStore, estimate_tokens, extract_profile_updates
from model_provider import build_chat_model


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """Agent B: within-session memory + persistent `User.md` + compact memory."""

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
        )
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        return self.thread_tokens.get(thread_id, 0)

    def prompt_token_usage(self, thread_id: str) -> int:
        return self.thread_prompt_tokens.get(thread_id, 0)

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        return self.compact_memory.compaction_count(thread_id)

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        # 1-2. Extract stable profile facts and persist into User.md
        updates = extract_profile_updates(message)
        if updates:
            self.profile_store.upsert_facts(user_id, updates)

        # 3. Append user message to compact memory
        self.compact_memory.append(thread_id, "user", message)

        # 4. Estimate prompt context load (User.md + summary + recent messages)
        prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)

        # 5. Generate deterministic response from persisted memory
        reply_text = self._offline_response(user_id, thread_id, message)

        # 6. Append assistant reply and update counters
        self.compact_memory.append(thread_id, "assistant", reply_text)
        self.thread_tokens[thread_id] = (
            self.thread_tokens.get(thread_id, 0)
            + estimate_tokens(message)
            + estimate_tokens(reply_text)
        )
        self.thread_prompt_tokens[thread_id] = self.thread_prompt_tokens.get(thread_id, 0) + prompt_tokens

        return {
            "response": reply_text,
            "prompt_tokens": prompt_tokens,
            "mode": "offline",
        }

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        profile_text = self.profile_store.read_text(user_id)
        ctx = self.compact_memory.context(thread_id)
        summary_text = str(ctx.get("summary", ""))
        recent_messages: list[dict[str, str]] = ctx.get("messages", [])  # type: ignore[assignment]
        recent_tokens = sum(estimate_tokens(m.get("content", "")) for m in recent_messages)
        return estimate_tokens(profile_text) + estimate_tokens(summary_text) + recent_tokens

    def _offline_response(self, user_id: str, thread_id: str, message: str) -> str:
        facts = self.profile_store.read_facts(user_id)
        cf = message.casefold()

        is_recall = "?" in message or any(
            kw in cf
            for kw in (
                "tên gì",
                "tên mình",
                "ở đâu",
                "nơi ở",
                "nghề",
                "style",
                "kiểu trả lời",
                "như thế nào",
                "đồ uống",
                "món ăn",
                "nuôi",
                "con gì",
                "nhắc lại",
                "tóm tắt",
                "mối quan tâm",
                "là ai",
            )
        )

        if not is_recall:
            if facts.get("name"):
                return f"Đã ghi nhận thông tin cho {facts['name']}."
            return "Đã ghi nhận thông tin vào hồ sơ."

        if not facts:
            return "Hiện mình chưa có thông tin hồ sơ nào được lưu."

        parts: list[str] = []
        if any(k in cf for k in ("tên", "là ai", "tóm tắt")) and "name" in facts:
            parts.append(f"Tên của bạn là {facts['name']}")
        if any(k in cf for k in ("ở đâu", "nơi ở", "đang ở", "sống ở", "còn ở", "nơi mình", "đang sống", "chỗ ở")) and "location" in facts:
            parts.append(f"nơi ở hiện tại là {facts['location']}")
        if any(k in cf for k in ("nghề", "tóm tắt")) and "profession" in facts:
            parts.append(f"nghề nghiệp hiện tại là {facts['profession']}")
        if any(k in cf for k in ("style", "kiểu trả lời", "như thế nào")) and "response_style" in facts:
            parts.append(f"style trả lời bạn thích là {facts['response_style']}")
        if any(k in cf for k in ("quan tâm", "tóm tắt")) and "interests" in facts:
            parts.append(f"mối quan tâm kỹ thuật chính là {facts['interests']}")
        if "đồ uống" in cf and "favorite_drink" in facts:
            parts.append(f"đồ uống yêu thích là {facts['favorite_drink']}")
        if "món ăn" in cf and "favorite_food" in facts:
            parts.append(f"món ăn yêu thích là {facts['favorite_food']}")
        if any(k in cf for k in ("nuôi", "con gì")) and "pet" in facts:
            parts.append(f"bạn nuôi {facts['pet']}")

        if not parts:
            # Fallback to summarizing known profile facts if question wording is broad
            summary_items = [f"{k}: {v}" for k, v in facts.items()]
            return "Thông tin đã lưu: " + "; ".join(summary_items) + "."

        return ", ".join(parts) + "."

    def _maybe_build_langchain_agent(self):
        raise NotImplementedError
