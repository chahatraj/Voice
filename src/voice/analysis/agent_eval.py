"""Deterministic multi-domain voice-agent parser and cascade evaluator.

Covers all 32 tasks across clinical, legal, finance, and daily-life domains without
subjective LLM-as-a-judge variance.
"""

from __future__ import annotations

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
    """Parses a normalized multi-domain spoken command into a structured ToolCall."""
    norm = normalize_text(transcript, normalize_numerals=True)
    tokens = norm.split()
    tok_set = set(tokens)
    if not tokens:
        return None

    # --- CLINICAL ---
    if "chart" in tok_set:
        pat = (
            "maria gomez"
            if ("maria" in tok_set and "gomez" in tok_set)
            else "corrupted"
        )
        return ToolCall("open_chart", {"patient": pat})
    if "visit" in tok_set:
        day = "monday" if "monday" in tok_set else "unknown"
        return ToolCall("book_visit", {"day": day, "hour": _extract_int(tokens)})
    if "scans" in tok_set or "chest" in tok_set:
        exam = (
            "chest scans"
            if ("chest" in tok_set and "scans" in tok_set)
            else "corrupted"
        )
        chk = "scripts" if "scripts" in tok_set else "unknown"
        return ToolCall(
            "order_diagnostics",
            {"count": _extract_int(tokens), "exam": exam, "check": chk},
        )
    if "dispense" in tok_set:
        form = "tablets" if "tablets" in tok_set else "corrupted"
        alert = (
            "pulse drops"
            if ("pulse" in tok_set and "drops" in tok_set)
            else "corrupted"
        )
        return ToolCall(
            "dispense_med", {"qty": _extract_int(tokens), "form": form, "alert": alert}
        )
    if "allergy" in tok_set:
        prio = 3 if "third" in tok_set else _extract_int(tokens)
        area = (
            "throat health"
            if ("throat" in tok_set and "health" in tok_set)
            else "corrupted"
        )
        return ToolCall("update_allergy", {"priority": prio, "area": area})
    if "refill" in tok_set:
        day = "thursday" if "thursday" in tok_set else "unknown"
        plan = "therapy" if "therapy" in tok_set else "unknown"
        return ToolCall(
            "refill_rx", {"qty": _extract_int(tokens), "day": day, "plan": plan}
        )
    if "prescribe" in tok_set:
        ind = (
            "blood pressure"
            if ("blood" in tok_set and "pressure" in tok_set)
            else "corrupted"
        )
        dose = _extract_int(tokens) if "milligrams" in tok_set else None
        return ToolCall("prescribe_dose", {"dose_mg": dose, "indication": ind})
    if "oxygen" in tok_set:
        liters = _extract_int(tokens) if "liters" in tok_set else None
        return ToolCall("set_oxygen", {"liters": liters})

    # --- LEGAL ---
    if "case" in tok_set and "file" in tok_set:
        return ToolCall("open_case", {"case_number": _extract_int(tokens)})
    if "hearing" in tok_set:
        day = "monday" if "monday" in tok_set else "unknown"
        return ToolCall("set_hearing", {"day": day, "hour": _extract_int(tokens)})
    if "seal" in tok_set:
        doc = "drafts" if "drafts" in tok_set else "corrupted"
        exp = "logs" if "logs" in tok_set else "corrupted"
        return ToolCall(
            "seal_records", {"count": _extract_int(tokens), "doc": doc, "export": exp}
        )
    if "briefs" in tok_set or ("archive" in tok_set and "signed" in tok_set):
        doc = "briefs" if "briefs" in tok_set else "corrupted"
        ver = "facts" if "facts" in tok_set else "corrupted"
        return ToolCall("archive_legal", {"doc": doc, "verify": ver})
    if "clause" in tok_set:
        day = "thursday" if "thursday" in tok_set else "unknown"
        kind = "oath" if "oath" in tok_set else "unknown"
        return ToolCall(
            "flag_clause", {"clause": _extract_int(tokens), "day": day, "kind": kind}
        )
    if "notices" in tok_set or ("party" in tok_set and "court" in tok_set):
        scope = "both" if "both" in tok_set else "unknown"
        party = "third" if "third" in tok_set else "unknown"
        venue = "north" if "north" in tok_set else "unknown"
        return ToolCall(
            "dispatch_notice", {"scope": scope, "party": party, "venue": venue}
        )
    if "extension" in tok_set:
        return ToolCall("grant_extension", {"days": _extract_int(tokens)})
    if "compliance" in tok_set:
        sec = (
            "tax"
            if "tax" in tok_set
            else ("tasks" if "tasks" in tok_set else "unknown")
        )
        idx = 6 if "sixth" in tok_set else _extract_int(tokens)
        return ToolCall("open_compliance", {"section": sec, "audit_index": idx})

    # --- FINANCE ---
    if "sort" in tok_set:
        field = "price" if "price" in tok_set else "unknown"
        order = (
            "asc" if "low" in tok_set else ("desc" if "high" in tok_set else "unknown")
        )
        return ToolCall("apply_sort", {"field": field, "order": order})
    if "balance" in tok_set:
        acct = "checking" if "checking" in tok_set else "unknown"
        mon = "april" if "april" in tok_set else "unknown"
        return ToolCall("get_balance", {"account": acct, "month": mon})
    if "add" in tok_set and "cart" in tok_set:
        nums = [_WORD_TO_INT[t] for t in tokens if t in _WORD_TO_INT]
        q1 = nums[0] if len(nums) > 0 else None
        q2 = nums[1] if len(nums) > 1 else None
        i1 = "red bags" if ("red" in tok_set and "bags" in tok_set) else "corrupted"
        i2 = "spoons" if "spoons" in tok_set else "corrupted"
        return ToolCall(
            "add_to_cart", {"items": [{"item": i1, "qty": q1}, {"item": i2, "qty": q2}]}
        )
    if "download" in tok_set:
        month = "march" if "march" in tok_set else "unknown"
        doc_type = "receipts" if "receipts" in tok_set else "unknown"
        notify = "billing" if ("ask" in tok_set and "billing" in tok_set) else "none"
        return ToolCall(
            "download_docs", {"month": month, "doc_type": doc_type, "notify": notify}
        )
    if "select" in tok_set and "warehouse" in tok_set:
        style = "thick" if "thick" in tok_set else "unknown"
        wh = "north" if "north" in tok_set else "unknown"
        return ToolCall(
            "select_inventory",
            {"qty": _extract_int(tokens), "style": style, "warehouse": wh},
        )
    if "wire" in tok_set:
        wi = 3 if "third" in tok_set else _extract_int(tokens)
        rec = "brother" if "brother" in tok_set else "unknown"
        day = "thursday" if "thursday" in tok_set else "unknown"
        return ToolCall(
            "approve_wire", {"wire_index": wi, "recipient": rec, "day": day}
        )
    if "transfer" in tok_set:
        acct = "savings" if "savings" in tok_set else "unknown"
        return ToolCall(
            "transfer_funds", {"amount": _extract_int(tokens), "account": acct}
        )
    if "send" in tok_set and "entrance" in tok_set:
        pkg = (
            "thick pack" if ("thick" in tok_set and "pack" in tok_set) else "corrupted"
        )
        drop = "back" if "back" in tok_set else "unknown"
        return ToolCall("route_delivery", {"package": pkg, "drop_point": drop})

    # --- DAILY / BROWSER ---
    if "open" in tok_set and "tab" in tok_set:
        site = "gmail" if "gmail" in tok_set else (tokens[1] if len(tokens) > 1 else "")
        return ToolCall("browser_open_tab", {"site": site})
    if "alarm" in tok_set:
        period = (
            "am"
            if "morning" in tok_set
            else ("pm" if "evening" in tok_set else "unknown")
        )
        return ToolCall("set_alarm", {"hour": _extract_int(tokens), "period": period})
    if "filter" in tok_set:
        cat = "flights" if "flights" in tok_set else "unknown"
        return ToolCall(
            "filter_results", {"nonstop": "nonstop" in tok_set, "category": cat}
        )
    if "run" in tok_set and "archive" in tok_set:
        action = "tests" if "tests" in tok_set else "unknown"
        target = "scripts" if "scripts" in tok_set else "unknown"
        return ToolCall("run_pipeline", {"action": action, "archive_target": target})
    if "book" in tok_set and "room" in tok_set:
        ri = 3 if "third" in tok_set else _extract_int(tokens[:4])
        day = "thursday" if "thursday" in tok_set else "unknown"
        return ToolCall(
            "book_room",
            {"room_index": ri, "day": day, "hour": _extract_int(tokens[-2:])},
        )
    if "copy" in tok_set and "files" in tok_set:
        scope = "both" if "both" in tok_set else "unknown"
        dest = "auth path" if ("auth" in tok_set and "path" in tok_set) else "corrupted"
        return ToolCall("copy_files", {"scope": scope, "destination": dest})
    if "open" in tok_set and (
        "sheet" in tok_set or "seat" in tok_set or "column" in tok_set
    ):
        doc = (
            "budget sheet"
            if ("budget" in tok_set and "sheet" in tok_set)
            else "corrupted"
        )
        return ToolCall(
            "edit_spreadsheet", {"doc": doc, "lock_col": _extract_int(tokens)}
        )
    if "dashboard" in tok_set:
        sec = (
            "tasks"
            if "tasks" in tok_set
            else ("tax" if "tax" in tok_set else "unknown")
        )
        win = "week" if ("this" in tok_set and "week" in tok_set) else "unknown"
        return ToolCall("open_dashboard", {"section": sec, "window": win})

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
    mode = "none" if success else ("wrong_tool" if not tool_exact else "slot_corrupted")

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
