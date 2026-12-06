"""Deterministic downstream browser/voice-agent parser and cascade evaluator.

Avoids subjective LLM-as-a-judge variance by mapping ASR transcripts to structured
ToolCall objects using an explicit, inspectable grammar/slot parser (while keeping
the interface open to plug in a local LLM tool-caller for direct comparison).
"""

from __future__ import annotations

import re
from typing import Callable, Sequence

from voice.analysis.wer import normalize_text, score_transcript
from voice.types import AgentOutcome, AgentTaskSpec, ToolCall

_WORD_TO_INT: dict[str, int] = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "thirteenth": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "third": 3,
    "sixth": 6,
    "thirty": 30,
    "fifty": 50,
    "sixty": 60,
}


def _extract_int(tokens: Sequence[str], default: int | None = None) -> int | None:
    for tok in tokens:
        if tok in _WORD_TO_INT:
            return _WORD_TO_INT[tok]
        if tok.isdigit():
            return int(tok)
    return default


def deterministic_tool_parser(transcript: str) -> ToolCall | None:
    """Parses a normalized spoken voice-agent command into a structured ToolCall.

    Faithfully reflects real voice-agent slot sensitivity: if ASR corrupts a critical
    phoneme (e.g. 'sixteen' -> 'sixty', 'tasks' -> 'tax', 'three' -> 'tree', 'drafts'
    -> 'draft', 'bags' -> 'back'), the extracted argument or tool changes deterministically.
    """
    norm = normalize_text(transcript, normalize_numerals=True)
    tokens = norm.split()
    tok_set = set(tokens)
    if not tokens:
        return None

    # 1. Browser open tab
    if "open" in tok_set and "tab" in tok_set:
        site = "gmail" if "gmail" in tok_set else (tokens[1] if len(tokens) > 1 else "")
        return ToolCall("browser_open_tab", {"site": site})

    # 2. Browser search
    if "search" in tok_set:
        engine = "google" if "google" in tok_set else "unknown"
        m = re.search(r"for (.+)$", norm)
        query = m.group(1).strip() if m else ""
        return ToolCall("browser_search", {"engine": engine, "query": query})

    # 3. Alarm
    if "alarm" in tok_set:
        hour = _extract_int(tokens)
        period = (
            "am"
            if "morning" in tok_set
            else ("pm" if "evening" in tok_set else "unknown")
        )
        return ToolCall("set_alarm", {"hour": hour, "period": period})

    # 4. Schedule meeting
    if "schedule" in tok_set and "meeting" in tok_set:
        days = (
            "monday",
            "tuesday",
            "wednesday",
            "thursday",
            "friday",
            "saturday",
            "sunday",
        )
        day = next((d for d in days if d in tok_set), "unknown")
        hour = _extract_int(tokens)
        return ToolCall(
            "create_event", {"title": "team meeting", "day": day, "hour": hour}
        )

    # 5. Sort product list
    if "sort" in tok_set:
        field = "price" if "price" in tok_set else "unknown"
        order = (
            "asc" if "low" in tok_set else ("desc" if "high" in tok_set else "unknown")
        )
        return ToolCall("apply_sort", {"field": field, "order": order})

    # 6. Mute audio
    if "mute" in tok_set and "volume" in tok_set:
        return ToolCall("set_volume", {"muted": True})

    # 7. Export files (coda cluster: drafts, six, logs)
    if "export" in tok_set:
        folder = (
            "drafts"
            if "drafts" in tok_set
            else ("draft" if "draft" in tok_set else "unknown")
        )
        count = _extract_int(tokens)
        item_type = (
            "logs" if "logs" in tok_set else ("log" if "log" in tok_set else "unknown")
        )
        return ToolCall(
            "export_files", {"folder": folder, "count": count, "item_type": item_type}
        )

    # 8. Add to cart (coda cluster: six, red bags, five, spoons)
    if "add" in tok_set and "cart" in tok_set:
        nums = [_WORD_TO_INT[t] for t in tokens if t in _WORD_TO_INT]
        q1 = nums[0] if len(nums) > 0 else None
        q2 = nums[1] if len(nums) > 1 else None
        item1 = "red bags" if ("red" in tok_set and "bags" in tok_set) else "corrupted"
        item2 = "spoons" if "spoons" in tok_set else "corrupted"
        return ToolCall(
            "add_to_cart",
            {"items": [{"item": item1, "qty": q1}, {"item": item2, "qty": q2}]},
        )

    # 9. Filter flights
    if "filter" in tok_set:
        nonstop = "nonstop" in tok_set
        cat = (
            "flights"
            if "flights" in tok_set
            else ("flight" if "flight" in tok_set else "unknown")
        )
        return ToolCall("filter_results", {"nonstop": nonstop, "category": cat})

    # 10. Run pipeline (tests, scripts)
    if "run" in tok_set and "archive" in tok_set:
        action = "tests" if "tests" in tok_set else "unknown"
        archive_target = "scripts" if "scripts" in tok_set else "unknown"
        return ToolCall(
            "run_pipeline", {"action": action, "archive_target": archive_target}
        )

    # 11. Create order (slabs of cheese, kids)
    if "order" in tok_set:
        qty = _extract_int(tokens)
        item = (
            "slabs of cheese"
            if ("slabs" in tok_set and "cheese" in tok_set)
            else "corrupted"
        )
        recipient = "kids" if "kids" in tok_set else "unknown"
        return ToolCall(
            "create_order", {"qty": qty, "item": item, "recipient": recipient}
        )

    # 12. Download receipts (receipts, ask)
    if "download" in tok_set:
        month = "march" if "march" in tok_set else "unknown"
        doc_type = "receipts" if "receipts" in tok_set else "unknown"
        notify = "billing" if ("ask" in tok_set and "billing" in tok_set) else "none"
        return ToolCall(
            "download_docs", {"month": month, "doc_type": doc_type, "notify": notify}
        )

    # 13. Book room (third, thursday, three)
    if "book" in tok_set and "room" in tok_set:
        room_index = 3 if "third" in tok_set else _extract_int(tokens[:4])
        day = "thursday" if "thursday" in tok_set else "unknown"
        hour = _extract_int(tokens[-2:])
        return ToolCall(
            "book_room", {"room_index": room_index, "day": day, "hour": hour}
        )

    # 14. Update setting (theme, health)
    if "switch" in tok_set:
        setting = "theme" if "theme" in tok_set else "unknown"
        val = (
            "dark health"
            if ("dark" in tok_set and "health" in tok_set)
            else "corrupted"
        )
        return ToolCall("update_setting", {"setting": setting, "value": val})

    # 15. Select inventory (three, thick, north)
    if "select" in tok_set and "warehouse" in tok_set:
        qty = _extract_int(tokens)
        style = "thick" if "thick" in tok_set else "unknown"
        wh = "north" if "north" in tok_set else "unknown"
        return ToolCall(
            "select_inventory", {"qty": qty, "style": style, "warehouse": wh}
        )

    # 16. Reply message (brother, third, thread)
    if "reply" in tok_set:
        recipient = "brother" if "brother" in tok_set else "unknown"
        thread_index = 3 if ("third" in tok_set and "thread" in tok_set) else None
        return ToolCall(
            "reply_message", {"recipient": recipient, "thread_index": thread_index}
        )

    # 17. Reschedule event (math, thirteenth)
    if "move" in tok_set and "review" in tok_set:
        title = "math review" if "math" in tok_set else "corrupted"
        day_of_month = 13 if "thirteenth" in tok_set else _extract_int(tokens)
        return ToolCall(
            "reschedule_event", {"title": title, "day_of_month": day_of_month}
        )

    # 18. Copy files (both, auth, path)
    if "copy" in tok_set and "files" in tok_set:
        scope = "both" if "both" in tok_set else "unknown"
        dest = "auth path" if ("auth" in tok_set and "path" in tok_set) else "corrupted"
        return ToolCall("copy_files", {"scope": scope, "destination": dest})

    # 19. Transfer funds (sixteen, savings)
    if "transfer" in tok_set:
        amount = _extract_int(tokens)
        account = "savings" if "savings" in tok_set else "unknown"
        return ToolCall("transfer_funds", {"amount": amount, "account": account})

    # 20. Edit spreadsheet (budget sheet, three)
    if "open" in tok_set and (
        "sheet" in tok_set or "seat" in tok_set or "column" in tok_set
    ):
        doc = (
            "budget sheet"
            if ("budget" in tok_set and "sheet" in tok_set)
            else "corrupted"
        )
        lock_col = _extract_int(tokens)
        return ToolCall("edit_spreadsheet", {"doc": doc, "lock_col": lock_col})

    # 21. Set timer (fifteen)
    if "timer" in tok_set:
        return ToolCall("set_timer", {"minutes": _extract_int(tokens)})

    # 22. Open dashboard (tasks vs tax, this)
    if "dashboard" in tok_set:
        section = (
            "tasks"
            if "tasks" in tok_set
            else ("tax" if "tax" in tok_set else "unknown")
        )
        window = "week" if ("this" in tok_set and "week" in tok_set) else "unknown"
        return ToolCall("open_dashboard", {"section": section, "window": window})

    # 23. Route delivery (thick pack, back)
    if "send" in tok_set and "entrance" in tok_set:
        pkg = (
            "thick pack" if ("thick" in tok_set and "pack" in tok_set) else "corrupted"
        )
        drop = "back" if "back" in tok_set else "unknown"
        return ToolCall("route_delivery", {"package": pkg, "drop_point": drop})

    # 24. Contact support (ask, sixth)
    if "support" in tok_set or "reset" in tok_set:
        action = "reset" if ("ask" in tok_set and "reset" in tok_set) else "corrupted"
        key_index = 6 if "sixth" in tok_set else _extract_int(tokens)
        return ToolCall("contact_support", {"action": action, "key_index": key_index})

    return None


def evaluate_agent_transcript(
    task: AgentTaskSpec,
    transcript: str,
    speaker_id: str,
    l1_language: str,
    is_native: bool,
    asr_model: str,
    parser: Callable[[str], ToolCall | None] = deterministic_tool_parser,
) -> AgentOutcome:
    """Evaluates one transcribed command against its ground-truth ToolCall."""
    wer_res = score_transcript(task.spoken_prompt, transcript, normalize_numerals=True)
    wer = float(wer_res["wer"])
    wrong_set = set(wer_res["wrong_words"])  # type: ignore[arg-type]
    corrupted = tuple(tok for tok in task.critical_slot_tokens if tok in wrong_set)

    pred = parser(transcript)
    if pred is None:
        return AgentOutcome(
            task_id=task.task_id,
            speaker_id=speaker_id,
            l1_language=l1_language,
            is_native=is_native,
            stress_category=task.stress_category,
            asr_model=asr_model,
            transcript=transcript,
            wer=wer,
            predicted_call=None,
            tool_name_exact=False,
            arguments_exact=False,
            task_success=False,
            failure_mode="parse_failed",
            corrupted_critical_tokens=corrupted,
        )

    tool_exact = pred.tool_name == task.expected_call.tool_name
    args_exact = pred.arguments == task.expected_call.arguments
    success = tool_exact and args_exact
    if success:
        mode = "none"
    elif not tool_exact:
        mode = "wrong_tool"
    else:
        mode = "slot_corrupted"

    return AgentOutcome(
        task_id=task.task_id,
        speaker_id=speaker_id,
        l1_language=l1_language,
        is_native=is_native,
        stress_category=task.stress_category,
        asr_model=asr_model,
        transcript=transcript,
        wer=wer,
        predicted_call=pred,
        tool_name_exact=tool_exact,
        arguments_exact=args_exact,
        task_success=success,
        failure_mode=mode,
        corrupted_critical_tokens=corrupted,
    )
