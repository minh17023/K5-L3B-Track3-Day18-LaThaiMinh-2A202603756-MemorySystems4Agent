from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

from vi_text import find_known_locations, normalize_text, split_sentences

# Schema gợi ý (CHO SẴN): các field mà câu hỏi recall trong `lab/raw-data/` cần tới.
# Không bắt buộc lưu đúng dạng key-value này (lưu câu khẳng định nguyên văn rồi truy xuất
# theo từ khoá cũng được); tách fact thành field có cấu trúc là hướng bonus "Entity extraction".
PROFILE_FIELDS = {
    "name": "Tên",
    "location": "Nơi ở hiện tại",
    "profession": "Nghề nghiệp hiện tại",
    "response_style": "Style trả lời mong muốn",
    "interests": "Mối quan tâm kỹ thuật",
    "favorite_drink": "Đồ uống yêu thích",
    "favorite_food": "Món ăn yêu thích",
    "pet": "Thú cưng",
}

_SAFE_USER_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_FACT_LINE_RE = re.compile(r"^-\s*\*\*([^*]+)\*\*:\s*(.+)$")
_PLAIN_FACT_RE = re.compile(r"^-\s*([A-Za-z0-9_]+):\s*(.+)$")

_NOISE_PHRASES = (
    "chỉ là câu đùa",
    "đùa với đồng nghiệp",
    "nói đùa",
    "chỉ là nơi đi họp",
    "chỉ là nơi mình vừa bay ra họp",
    "không sống ở đó",
    "không phải nơi ở hiện tại",
    "đừng lấy nó làm nơi ở",
    "ví dụ cũ",
)

_QUESTION_STARTERS = (
    "bạn có biết",
    "bạn có thể nhắc lại",
    "bạn thử nhớ lại",
    "nhắc lại",
    "cho mình hỏi",
    "hãy cho biết",
)


def estimate_tokens(text: str) -> int:
    """Estimate token count deterministically (~4 characters per token)."""

    stripped = (text or "").strip()
    if not stripped:
        return 0
    return max(1, (len(stripped) + 3) // 4)


@dataclass
class UserProfileStore:
    """Persistent storage for `User.md`."""

    root_dir: Path

    def path_for(self, user_id: str) -> Path:
        cleaned = (user_id or "").strip()
        if not cleaned or ".." in cleaned or "/" in cleaned or "\\" in cleaned or ":" in cleaned or "\x00" in cleaned:
            raise ValueError(f"Unsafe user_id: {user_id!r}")

        if _SAFE_USER_RE.fullmatch(cleaned):
            folder = cleaned
        else:
            slug = re.sub(r"[^A-Za-z0-9._-]+", "_", cleaned).strip("_") or "user"
            digest = hashlib.sha256(cleaned.encode("utf-8")).hexdigest()[:8]
            folder = f"{slug}_{digest}"

        target = (self.root_dir / folder / "User.md").resolve()
        if not target.is_relative_to(self.root_dir.resolve()):
            raise ValueError(f"Path escapes root_dir for user_id: {user_id!r}")
        return target

    def read_text(self, user_id: str) -> str:
        path = self.path_for(user_id)
        if not path.exists():
            return ""
        return path.read_text(encoding="utf-8")

    def write_text(self, user_id: str, content: str) -> Path:
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        if not search_text:
            return False
        current = self.read_text(user_id)
        if search_text not in current:
            return False
        updated = current.replace(search_text, replacement, 1)
        self.write_text(user_id, updated)
        return True

    def file_size(self, user_id: str) -> int:
        path = self.path_for(user_id)
        if not path.exists():
            return 0
        return path.stat().st_size

    def read_facts(self, user_id: str) -> dict[str, str]:
        """Parse structured facts from `User.md`."""

        text = self.read_text(user_id)
        if not text.strip():
            return {}
        facts: dict[str, str] = {}
        for raw_line in text.splitlines():
            line = raw_line.strip()
            match = _FACT_LINE_RE.match(line) or _PLAIN_FACT_RE.match(line)
            if match:
                key = match.group(1).strip()
                value = match.group(2).strip()
                if key and value:
                    facts[key] = value
        return facts

    def upsert_facts(self, user_id: str, updates: dict[str, str]) -> Path:
        """Merge new facts into `User.md` and persist to disk."""

        facts = self.read_facts(user_id)
        for key, value in updates.items():
            clean_val = normalize_text(value)
            if not clean_val:
                continue
            if key in {"response_style", "interests"} and key in facts:
                existing_parts = [p.strip() for p in facts[key].split(",") if p.strip()]
                new_parts = [p.strip() for p in clean_val.split(",") if p.strip()]
                merged = list(existing_parts)
                existing_cf = {p.casefold() for p in existing_parts}
                for part in new_parts:
                    if part.casefold() not in existing_cf:
                        merged.append(part)
                        existing_cf.add(part.casefold())
                facts[key] = ", ".join(merged)
            else:
                facts[key] = clean_val

        lines = [f"# User Profile: {user_id}", ""]
        for key, value in facts.items():
            lines.append(f"- **{key}**: {value}")
        return self.write_text(user_id, "\n".join(lines) + "\n")


def _is_question(sentence: str) -> bool:
    s = sentence.strip()
    if not s or s.endswith("?"):
        return True
    cf = s.casefold()
    if any(cf.startswith(prefix) for prefix in _QUESTION_STARTERS):
        return True
    if re.search(r"\b(phải không|đúng không|là gì|ở đâu|con gì|làm nghề gì)\b", cf):
        return True
    return False


def _extract_name(sentence: str) -> str | None:
    match = re.search(
        r"(?:mình tên là|tên mình là|tên là|mình tên)\s+([^.,;!?]+)",
        sentence,
        flags=re.IGNORECASE,
    )
    if not match:
        return None
    raw = match.group(1).strip()
    raw = re.split(r"\s+(?:và|nhưng|hiện|đang|còn)\b", raw, maxsplit=1, flags=re.IGNORECASE)[0].strip()
    raw = raw.strip(" .,:;\"'")
    return raw or None


def _extract_location(sentence: str) -> str | None:
    cf = sentence.casefold()
    if any(phrase in cf for phrase in ("chỉ là nơi đi họp", "bay ra họp", "không sống ở đó", "đừng lấy nó làm nơi ở", "ví dụ cũ")):
        return None
    has_residence_cue = bool(
        re.search(r"\b(ở|sống ở|chuyển sang|làm việc ở|hiện ở|nơi ở)\b", cf)
    )
    if not has_residence_cue:
        return None

    locations = find_known_locations(sentence)
    if not locations:
        return None

    affirmed: list[str] = []
    for loc, _ in locations:
        neg_pattern = re.compile(
            r"(?:không còn ở|không ở|không phải ở|từ|nhắc lại|nhắc)\s+" + re.escape(loc),
            flags=re.IGNORECASE,
        )
        if not neg_pattern.search(sentence):
            affirmed.append(loc)

    if affirmed:
        return affirmed[-1]
    return None


def _extract_profession(sentence: str) -> str | None:
    clauses = [c.strip() for c in re.split(r"[,;]", sentence) if c.strip()]
    for clause in clauses:
        cf = clause.casefold()
        if any(bad in cf for bad in ("câu đùa", "đùa", "không còn làm", "đừng nói")):
            continue
        match = re.search(
            r"(?:nghề nghiệp(?: hiện tại)?(?: vẫn)? là|nghề(?: của mình)?(?: vẫn)? là|"
            r"chuyển sang làm|chuyển sang|đang làm|làm nghề|làm)\s+"
            r"([A-Za-zÀ-ỹ0-9\s\-/]+?)(?:\s+(?:cho|ở|tại|nữa|nhé|chứ|vì|và|nhưng)\b|[.,;!?]|$)",
            clause,
            flags=re.IGNORECASE,
        )
        if not match:
            continue
        candidate = match.group(1).strip(" .,:;\"'")
        candidate_cf = candidate.casefold()
        # Avoid matching non-profession phrases like "việc ở Đà Nẵng" or "bài tập"
        if any(
            kw in candidate_cf
            for kw in (
                "engineer",
                "developer",
                "scientist",
                "manager",
                "designer",
                "analyst",
                "architect",
                "kỹ sư",
                "lập trình",
                "sinh viên",
                "giáo viên",
                "bác sĩ",
                "chuyên viên",
            )
        ):
            return candidate
    return None


def _extract_response_style(sentence: str) -> str | None:
    cf = sentence.casefold()
    if not any(kw in cf for kw in ("trả lời", "style", "giải thích", "bullet", "câu trả lời", "trình bày")):
        return None
    styles: list[str] = []
    if "3 bullet" in cf:
        styles.append("3 bullet")
    elif "bullet ngắn" in cf or "bullet" in cf:
        styles.append("bullet ngắn")
    if "ngắn gọn" in cf or "gọn" in cf or "ngắn và có cấu trúc" in cf:
        styles.append("ngắn gọn")
    if "có cấu trúc" in cf:
        styles.append("có cấu trúc")
    if "ví dụ thực chiến" in cf:
        styles.append("có ví dụ thực chiến")
    elif "ví dụ thực tế" in cf:
        styles.append("có ví dụ thực tế")
    if "trade-off" in cf:
        styles.append("nhấn mạnh trade-off")
    if styles:
        return ", ".join(styles)
    return None


def _extract_interests(sentence: str) -> str | None:
    cf = sentence.casefold()
    found: list[str] = []
    known_tech = [
        ("Python", r"\bpython\b"),
        ("AI ứng dụng", r"\bai ứng dụng\b"),
        ("AI agent", r"\bai agent\b"),
        ("AI", r"\bai\b"),
        ("MLOps", r"\bmlops\b"),
        ("ML", r"\bml\b"),
        ("RAG", r"\brag\b"),
        ("async Python", r"\basync python\b"),
        ("benchmark memory", r"\bbenchmark memory\b"),
    ]
    if any(cue in cf for cue in ("thích", "quan tâm", "đang học", "đang ôn", "liên quan nhiều tới", "dài hạn:")):
        for label, pattern in known_tech:
            if re.search(pattern, sentence, flags=re.IGNORECASE):
                if label == "AI" and any(x in found for x in ("AI ứng dụng", "AI agent")):
                    continue
                found.append(label)
    if found:
        return ", ".join(found)
    return None


def _extract_drink(sentence: str) -> str | None:
    match = re.search(
        r"(?:đồ uống yêu thích(?: của mình)? là|vẫn uống)\s+([^.,;!?]+?)(?:\s+(?:như cũ|nhưng)\b|$)",
        sentence,
        flags=re.IGNORECASE,
    )
    if match:
        return match.group(1).strip(" .,:;\"'")
    if "cà phê sữa đá" in sentence.casefold() and "thích" in sentence.casefold():
        return "cà phê sữa đá"
    return None


def _extract_food(sentence: str) -> str | None:
    match = re.search(
        r"(?:món ăn yêu thích(?: của mình)? là)\s+([^.,;!?]+)",
        sentence,
        flags=re.IGNORECASE,
    )
    if match:
        return match.group(1).strip(" .,:;\"'")
    if "mì quảng" in sentence.casefold() and any(w in sentence.casefold() for w in ("ăn", "món ruột", "thích")):
        return "mì Quảng"
    return None


def _extract_pet(sentence: str) -> str | None:
    match = re.search(
        r"(?:mình nuôi|nuôi)\s+(?:một\s+)?(?:bé\s+)?([^.,;!?]+)",
        sentence,
        flags=re.IGNORECASE,
    )
    if match:
        return match.group(1).strip(" .,:;\"'")
    if "corgi" in sentence.casefold() and "bơ" in sentence.casefold():
        return "corgi tên Bơ"
    return None


def extract_profile_updates(message: str) -> dict[str, str]:
    """Convert raw user text into stable profile facts, handling corrections and noise."""

    updates: dict[str, str] = {}
    for sentence in split_sentences(message):
        if _is_question(sentence):
            continue

        name = _extract_name(sentence)
        if name:
            updates["name"] = name

        location = _extract_location(sentence)
        if location:
            updates["location"] = location

        profession = _extract_profession(sentence)
        if profession:
            updates["profession"] = profession

        style = _extract_response_style(sentence)
        if style:
            updates["response_style"] = style

        interests = _extract_interests(sentence)
        if interests:
            updates["interests"] = interests

        drink = _extract_drink(sentence)
        if drink:
            updates["favorite_drink"] = drink

        food = _extract_food(sentence)
        if food:
            updates["favorite_food"] = food

        pet = _extract_pet(sentence)
        if pet:
            updates["pet"] = pet

    return updates


def _condense_text(text: str, max_chars: int = 120) -> str:
    cleaned = normalize_text(text)
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[: max_chars - 3].rstrip() + "..."


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Create a compact summary of older messages while preserving short fact-bearing lines."""

    if not messages:
        return ""

    pinned: list[str] = []
    recent_condensed: list[str] = []
    seen: set[str] = set()

    for msg in messages:
        role = msg.get("role", "user")
        content = normalize_text(msg.get("content", ""))
        if not content:
            continue
        short = _condense_text(content, max_chars=110)
        line = f"[{role}] {short}"
        key = line.casefold()
        if key in seen:
            continue
        seen.add(key)

        is_fact_like = len(content) <= 120 and any(
            kw in content.casefold() for kw in ("tên", "sống ở", "nghề", "làm ", "thích", "chuyển sang")
        )
        if is_fact_like:
            pinned.append(line)
        else:
            recent_condensed.append(line)

    selected = pinned[:max_items]
    remaining_slots = max(1, max_items - len(selected))
    selected.extend(recent_condensed[-remaining_slots:])
    return "\n".join(selected)


@dataclass
class CompactMemoryManager:
    """Compact memory for long threads: keeps recent messages and summarizes older ones."""

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    def _ensure_thread(self, thread_id: str) -> dict[str, object]:
        if thread_id not in self.state:
            self.state[thread_id] = {
                "messages": [],
                "summary": "",
                "compactions": 0,
            }
        return self.state[thread_id]

    def append(self, thread_id: str, role: str, content: str) -> None:
        entry = self._ensure_thread(thread_id)
        messages: list[dict[str, str]] = entry["messages"]  # type: ignore[assignment]
        messages.append({"role": role, "content": content})

        summary: str = entry["summary"]  # type: ignore[assignment]
        total_tokens = estimate_tokens(summary) + sum(estimate_tokens(m["content"]) for m in messages)

        if total_tokens > self.threshold_tokens and len(messages) > self.keep_messages:
            if self.keep_messages > 0:
                older = messages[: -self.keep_messages]
                recent = messages[-self.keep_messages :]
            else:
                older = list(messages)
                recent = []

            combined_to_summarize: list[dict[str, str]] = []
            if summary.strip():
                for line in summary.splitlines():
                    clean_line = line.strip()
                    if clean_line:
                        # Strip existing [role] prefix if present to avoid nesting
                        stripped_line = re.sub(r"^\[[^\]]+\]\s*", "", clean_line)
                        combined_to_summarize.append({"role": "summary", "content": stripped_line})
            combined_to_summarize.extend(older)

            entry["summary"] = summarize_messages(combined_to_summarize, max_items=6)
            entry["messages"] = recent
            entry["compactions"] = int(entry["compactions"]) + 1  # type: ignore[arg-type]

    def context(self, thread_id: str) -> dict[str, object]:
        entry = self.state.get(thread_id)
        if not entry:
            return {"messages": [], "summary": "", "compactions": 0}
        return {
            "messages": list(entry["messages"]),  # type: ignore[arg-type]
            "summary": str(entry["summary"]),
            "compactions": int(entry["compactions"]),  # type: ignore[arg-type]
        }

    def compaction_count(self, thread_id: str) -> int:
        entry = self.state.get(thread_id)
        if not entry:
            return 0
        return int(entry["compactions"])  # type: ignore[arg-type]
