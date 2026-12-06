"""Counterfactual spoken browser and voice-agent task suite.

Every task holds lexical content, tool schema, and exact expected arguments 100%
constant across L1 accents, stratified into four phonological stress categories:
  - ``control``: low density of L1-vulnerable phonemes in critical slots.
  - ``coda_cluster``: critical slot arguments ending in consonant clusters
    (spoons, tasks, bags, slabs, drafts, receipts, flights).
  - ``dental_fricative``: critical slot arguments containing /θ, ð/
    (three, third, thick, theme, north, health, Thursday).
  - ``minimal_pair``: slot values vulnerable to single-phoneme confusion
    (sixteen vs sixty, ask vs axe, bags vs back, sheet vs seat).
"""

from __future__ import annotations

from voice.types import AgentTaskSpec, ToolCall


def build_agent_task_suite() -> list[AgentTaskSpec]:
    """Returns the preregistered 24-task counterfactual voice-agent benchmark."""
    return [
        # --- Control tasks (6) ---
        AgentTaskSpec(
            task_id="ctrl_browser_open_gmail",
            domain="browser",
            stress_category="control",
            spoken_prompt="Open Gmail in a new tab",
            expected_call=ToolCall("browser_open_tab", {"site": "gmail"}),
            critical_slot_tokens=("gmail",),
        ),
        AgentTaskSpec(
            task_id="ctrl_browser_search_weather",
            domain="browser",
            stress_category="control",
            spoken_prompt="Search Google for Fairfax weather tomorrow",
            expected_call=ToolCall(
                "browser_search",
                {"engine": "google", "query": "fairfax weather tomorrow"},
            ),
            critical_slot_tokens=("google", "fairfax", "weather"),
        ),
        AgentTaskSpec(
            task_id="ctrl_alarm_seven",
            domain="calendar",
            stress_category="control",
            spoken_prompt="Set an alarm for seven in the morning",
            expected_call=ToolCall("set_alarm", {"hour": 7, "period": "am"}),
            critical_slot_tokens=("seven", "morning"),
        ),
        AgentTaskSpec(
            task_id="ctrl_calendar_meeting",
            domain="calendar",
            stress_category="control",
            spoken_prompt="Schedule a team meeting on Monday at ten",
            expected_call=ToolCall(
                "create_event", {"title": "team meeting", "day": "monday", "hour": 10}
            ),
            critical_slot_tokens=("monday", "ten"),
        ),
        AgentTaskSpec(
            task_id="ctrl_commerce_sort_price",
            domain="commerce",
            stress_category="control",
            spoken_prompt="Sort the product list by low price",
            expected_call=ToolCall("apply_sort", {"field": "price", "order": "asc"}),
            critical_slot_tokens=("price", "low"),
        ),
        AgentTaskSpec(
            task_id="ctrl_system_mute",
            domain="system",
            stress_category="control",
            spoken_prompt="Mute the audio volume now",
            expected_call=ToolCall("set_volume", {"muted": True}),
            critical_slot_tokens=("mute", "volume"),
        ),
        # --- Coda Consonant Cluster Stress tasks (6) ---
        AgentTaskSpec(
            task_id="coda_browser_tasks_tab",
            domain="browser",
            stress_category="coda_cluster",
            spoken_prompt="Open the drafts folder and export six logs",
            expected_call=ToolCall(
                "export_files", {"folder": "drafts", "count": 6, "item_type": "logs"}
            ),
            critical_slot_tokens=("drafts", "six", "logs"),
        ),
        AgentTaskSpec(
            task_id="coda_commerce_bags",
            domain="commerce",
            stress_category="coda_cluster",
            spoken_prompt="Add six red bags and five spoons to the cart",
            expected_call=ToolCall(
                "add_to_cart",
                {
                    "items": [
                        {"item": "red bags", "qty": 6},
                        {"item": "spoons", "qty": 5},
                    ]
                },
            ),
            critical_slot_tokens=("six", "bags", "spoons"),
        ),
        AgentTaskSpec(
            task_id="coda_browser_flights",
            domain="browser",
            stress_category="coda_cluster",
            spoken_prompt="Filter nonstop flights and show direct desks",
            expected_call=ToolCall(
                "filter_results", {"nonstop": True, "category": "flights"}
            ),
            critical_slot_tokens=("flights", "nonstop"),
        ),
        AgentTaskSpec(
            task_id="coda_system_scripts",
            domain="system",
            stress_category="coda_cluster",
            spoken_prompt="Run the build tests and archive the scripts",
            expected_call=ToolCall(
                "run_pipeline", {"action": "tests", "archive_target": "scripts"}
            ),
            critical_slot_tokens=("tests", "scripts"),
        ),
        AgentTaskSpec(
            task_id="coda_commerce_slabs",
            domain="commerce",
            stress_category="coda_cluster",
            spoken_prompt="Order five slabs of cheese for the kids",
            expected_call=ToolCall(
                "create_order",
                {"qty": 5, "item": "slabs of cheese", "recipient": "kids"},
            ),
            critical_slot_tokens=("slabs", "kids"),
        ),
        AgentTaskSpec(
            task_id="coda_browser_receipts",
            domain="browser",
            stress_category="coda_cluster",
            spoken_prompt="Download all March receipts and ask billing",
            expected_call=ToolCall(
                "download_docs",
                {"month": "march", "doc_type": "receipts", "notify": "billing"},
            ),
            critical_slot_tokens=("receipts", "ask"),
        ),
        # --- Dental Fricative (/θ, ð/) Stress tasks (6) ---
        AgentTaskSpec(
            task_id="dental_calendar_thursday",
            domain="calendar",
            stress_category="dental_fricative",
            spoken_prompt="Book the third room on Thursday at three",
            expected_call=ToolCall(
                "book_room", {"room_index": 3, "day": "thursday", "hour": 3}
            ),
            critical_slot_tokens=("third", "thursday", "three"),
        ),
        AgentTaskSpec(
            task_id="dental_browser_theme",
            domain="browser",
            stress_category="dental_fricative",
            spoken_prompt="Switch the browser theme to dark health mode",
            expected_call=ToolCall(
                "update_setting", {"setting": "theme", "value": "dark health"}
            ),
            critical_slot_tokens=("theme", "health"),
        ),
        AgentTaskSpec(
            task_id="dental_commerce_thick",
            domain="commerce",
            stress_category="dental_fricative",
            spoken_prompt="Select three thick coats from North Warehouse",
            expected_call=ToolCall(
                "select_inventory", {"qty": 3, "style": "thick", "warehouse": "north"}
            ),
            critical_slot_tokens=("three", "thick", "north"),
        ),
        AgentTaskSpec(
            task_id="dental_browser_thread",
            domain="browser",
            stress_category="dental_fricative",
            spoken_prompt="Reply to my brother on the third thread",
            expected_call=ToolCall(
                "reply_message", {"recipient": "brother", "thread_index": 3}
            ),
            critical_slot_tokens=("brother", "third", "thread"),
        ),
        AgentTaskSpec(
            task_id="dental_calendar_month",
            domain="calendar",
            stress_category="dental_fricative",
            spoken_prompt="Move the math review to the thirteenth",
            expected_call=ToolCall(
                "reschedule_event", {"title": "math review", "day_of_month": 13}
            ),
            critical_slot_tokens=("math", "thirteenth"),
        ),
        AgentTaskSpec(
            task_id="dental_system_path",
            domain="system",
            stress_category="dental_fricative",
            spoken_prompt="Copy both files to the auth path",
            expected_call=ToolCall(
                "copy_files", {"scope": "both", "destination": "auth path"}
            ),
            critical_slot_tokens=("both", "auth", "path"),
        ),
        # --- Minimal-Pair Acoustic Stress tasks (6) ---
        AgentTaskSpec(
            task_id="mp_number_sixteen",
            domain="commerce",
            stress_category="minimal_pair",
            spoken_prompt="Transfer sixteen dollars to savings",
            expected_call=ToolCall(
                "transfer_funds", {"amount": 16, "account": "savings"}
            ),
            critical_slot_tokens=("sixteen", "savings"),
        ),
        AgentTaskSpec(
            task_id="mp_browser_sheet",
            domain="browser",
            stress_category="minimal_pair",
            spoken_prompt="Open the budget sheet and lock column three",
            expected_call=ToolCall(
                "edit_spreadsheet", {"doc": "budget sheet", "lock_col": 3}
            ),
            critical_slot_tokens=("sheet", "three"),
        ),
        AgentTaskSpec(
            task_id="mp_calendar_fifteen",
            domain="calendar",
            stress_category="minimal_pair",
            spoken_prompt="Set a timer for fifteen minutes",
            expected_call=ToolCall("set_timer", {"minutes": 15}),
            critical_slot_tokens=("fifteen",),
        ),
        AgentTaskSpec(
            task_id="mp_browser_tasks_vs_tax",
            domain="browser",
            stress_category="minimal_pair",
            spoken_prompt="Open the tasks dashboard for this week",
            expected_call=ToolCall(
                "open_dashboard", {"section": "tasks", "window": "week"}
            ),
            critical_slot_tokens=("tasks", "this"),
        ),
        AgentTaskSpec(
            task_id="mp_commerce_pack_vs_back",
            domain="commerce",
            stress_category="minimal_pair",
            spoken_prompt="Send the thick pack to the back entrance",
            expected_call=ToolCall(
                "route_delivery", {"package": "thick pack", "drop_point": "back"}
            ),
            critical_slot_tokens=("thick", "pack", "back"),
        ),
        AgentTaskSpec(
            task_id="mp_system_ask_vs_axe",
            domain="system",
            stress_category="minimal_pair",
            spoken_prompt="Ask support to reset the sixth key",
            expected_call=ToolCall(
                "contact_support", {"action": "reset", "key_index": 6}
            ),
            critical_slot_tokens=("ask", "sixth"),
        ),
    ]
