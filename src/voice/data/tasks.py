"""Multi-domain counterfactual spoken voice-agent task suite (32 tasks).

Spans four real-world action domains — including high-stakes settings motivated by
clinical ASR bias literature (Kumar et al., 2025) alongside everyday assistant tasks:
  - ``clinical`` (8 tasks): prescriptions, dosing, allergies, lab scans, triage.
  - ``legal`` (8 tasks): court filings, clauses, affidavits, witness deadlines.
  - ``finance`` (8 tasks): transfers, orders, billing receipts, fraud locks.
  - ``daily`` (8 tasks): browser tabs, calendars, spreadsheets, system controls.

Each domain is balanced across four phonological stress categories:
``control``, ``coda_cluster``, ``dental_fricative``, and ``minimal_pair``.
"""

from __future__ import annotations

from voice.types import AgentTaskSpec, ToolCall


def build_agent_task_suite() -> list[AgentTaskSpec]:
    """Returns the 32-task multi-domain counterfactual voice-agent benchmark."""
    return [
        # =====================================================================
        # DOMAIN 1: CLINICAL / HEALTHCARE (8 tasks)
        # =====================================================================
        AgentTaskSpec(
            task_id="clin_ctrl_chart",
            domain="clinical",
            stress_category="control",
            spoken_prompt="Open patient chart for Maria Gomez",
            expected_call=ToolCall("open_chart", {"patient": "maria gomez"}),
            critical_slot_tokens=("maria", "gomez"),
        ),
        AgentTaskSpec(
            task_id="clin_ctrl_followup",
            domain="clinical",
            stress_category="control",
            spoken_prompt="Schedule a follow up visit on Monday at ten",
            expected_call=ToolCall("book_visit", {"day": "monday", "hour": 10}),
            critical_slot_tokens=("monday", "ten"),
        ),
        AgentTaskSpec(
            task_id="clin_coda_scans",
            domain="clinical",
            stress_category="coda_cluster",
            spoken_prompt="Order six chest scans and check lab scripts",
            expected_call=ToolCall(
                "order_diagnostics",
                {"count": 6, "exam": "chest scans", "check": "scripts"},
            ),
            critical_slot_tokens=("six", "chest", "scans", "scripts"),
        ),
        AgentTaskSpec(
            task_id="clin_coda_tablets",
            domain="clinical",
            stress_category="coda_cluster",
            spoken_prompt="Dispense six tablets and log pulse drops",
            expected_call=ToolCall(
                "dispense_med", {"qty": 6, "form": "tablets", "alert": "pulse drops"}
            ),
            critical_slot_tokens=("six", "tablets", "drops"),
        ),
        AgentTaskSpec(
            task_id="clin_dental_allergy",
            domain="clinical",
            stress_category="dental_fricative",
            spoken_prompt="Flag third allergy and check throat health",
            expected_call=ToolCall(
                "update_allergy", {"priority": 3, "area": "throat health"}
            ),
            critical_slot_tokens=("third", "throat", "health"),
        ),
        AgentTaskSpec(
            task_id="clin_dental_inhaler",
            domain="clinical",
            stress_category="dental_fricative",
            spoken_prompt="Refill three inhalers for Thursday therapy",
            expected_call=ToolCall(
                "refill_rx", {"qty": 3, "day": "thursday", "plan": "therapy"}
            ),
            critical_slot_tokens=("three", "thursday", "therapy"),
        ),
        AgentTaskSpec(
            task_id="clin_mp_dose_sixteen",
            domain="clinical",
            stress_category="minimal_pair",
            spoken_prompt="Prescribe sixteen milligrams for daily blood pressure",
            expected_call=ToolCall(
                "prescribe_dose", {"dose_mg": 16, "indication": "blood pressure"}
            ),
            critical_slot_tokens=("sixteen", "milligrams"),
        ),
        AgentTaskSpec(
            task_id="clin_mp_dose_fifteen",
            domain="clinical",
            stress_category="minimal_pair",
            spoken_prompt="Set oxygen flow to fifteen liters now",
            expected_call=ToolCall("set_oxygen", {"liters": 15}),
            critical_slot_tokens=("fifteen", "liters"),
        ),
        # =====================================================================
        # DOMAIN 2: LEGAL / COMPLIANCE (8 tasks)
        # =====================================================================
        AgentTaskSpec(
            task_id="legal_ctrl_case",
            domain="legal",
            stress_category="control",
            spoken_prompt="Open case file number seven today",
            expected_call=ToolCall("open_case", {"case_number": 7}),
            critical_slot_tokens=("seven",),
        ),
        AgentTaskSpec(
            task_id="legal_ctrl_hearing",
            domain="legal",
            stress_category="control",
            spoken_prompt="Set hearing reminder for Monday at nine",
            expected_call=ToolCall("set_hearing", {"day": "monday", "hour": 9}),
            critical_slot_tokens=("monday", "nine"),
        ),
        AgentTaskSpec(
            task_id="legal_coda_drafts",
            domain="legal",
            stress_category="coda_cluster",
            spoken_prompt="Seal six witness drafts and export court logs",
            expected_call=ToolCall(
                "seal_records", {"count": 6, "doc": "drafts", "export": "logs"}
            ),
            critical_slot_tokens=("six", "drafts", "logs"),
        ),
        AgentTaskSpec(
            task_id="legal_coda_briefs",
            domain="legal",
            stress_category="coda_cluster",
            spoken_prompt="Archive the signed briefs and check facts",
            expected_call=ToolCall(
                "archive_legal", {"doc": "briefs", "verify": "facts"}
            ),
            critical_slot_tokens=("briefs", "facts"),
        ),
        AgentTaskSpec(
            task_id="legal_dental_clause",
            domain="legal",
            stress_category="dental_fricative",
            spoken_prompt="Flag clause thirteen on Thursday for oath review",
            expected_call=ToolCall(
                "flag_clause", {"clause": 13, "day": "thursday", "kind": "oath"}
            ),
            critical_slot_tokens=("thirteen", "thursday", "oath"),
        ),
        AgentTaskSpec(
            task_id="legal_dental_both",
            domain="legal",
            stress_category="dental_fricative",
            spoken_prompt="Send both third party notices to the north court",
            expected_call=ToolCall(
                "dispatch_notice", {"scope": "both", "party": "third", "venue": "north"}
            ),
            critical_slot_tokens=("both", "third", "north"),
        ),
        AgentTaskSpec(
            task_id="legal_mp_sixteen_days",
            domain="legal",
            stress_category="minimal_pair",
            spoken_prompt="Grant a sixteen day filing extension",
            expected_call=ToolCall("grant_extension", {"days": 16}),
            critical_slot_tokens=("sixteen",),
        ),
        AgentTaskSpec(
            task_id="legal_mp_tax_vs_tasks",
            domain="legal",
            stress_category="minimal_pair",
            spoken_prompt="Open the tax compliance folder for sixth audit",
            expected_call=ToolCall(
                "open_compliance", {"section": "tax", "audit_index": 6}
            ),
            critical_slot_tokens=("tax", "sixth"),
        ),
        # =====================================================================
        # DOMAIN 3: FINANCIAL / COMMERCE (8 tasks)
        # =====================================================================
        AgentTaskSpec(
            task_id="fin_ctrl_sort_price",
            domain="finance",
            stress_category="control",
            spoken_prompt="Sort the product list by low price",
            expected_call=ToolCall("apply_sort", {"field": "price", "order": "asc"}),
            critical_slot_tokens=("price", "low"),
        ),
        AgentTaskSpec(
            task_id="fin_ctrl_balance",
            domain="finance",
            stress_category="control",
            spoken_prompt="Show checking account balance for April",
            expected_call=ToolCall(
                "get_balance", {"account": "checking", "month": "april"}
            ),
            critical_slot_tokens=("checking", "april"),
        ),
        AgentTaskSpec(
            task_id="fin_coda_bags",
            domain="finance",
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
            task_id="fin_coda_receipts",
            domain="finance",
            stress_category="coda_cluster",
            spoken_prompt="Download all March receipts and ask billing",
            expected_call=ToolCall(
                "download_docs",
                {"month": "march", "doc_type": "receipts", "notify": "billing"},
            ),
            critical_slot_tokens=("receipts", "ask"),
        ),
        AgentTaskSpec(
            task_id="fin_dental_warehouse",
            domain="finance",
            stress_category="dental_fricative",
            spoken_prompt="Select three thick coats from North Warehouse",
            expected_call=ToolCall(
                "select_inventory", {"qty": 3, "style": "thick", "warehouse": "north"}
            ),
            critical_slot_tokens=("three", "thick", "north"),
        ),
        AgentTaskSpec(
            task_id="fin_dental_brother",
            domain="finance",
            stress_category="dental_fricative",
            spoken_prompt="Approve third wire to my brother on Thursday",
            expected_call=ToolCall(
                "approve_wire",
                {"wire_index": 3, "recipient": "brother", "day": "thursday"},
            ),
            critical_slot_tokens=("third", "brother", "thursday"),
        ),
        AgentTaskSpec(
            task_id="fin_mp_sixteen",
            domain="finance",
            stress_category="minimal_pair",
            spoken_prompt="Transfer sixteen dollars to savings",
            expected_call=ToolCall(
                "transfer_funds", {"amount": 16, "account": "savings"}
            ),
            critical_slot_tokens=("sixteen", "savings"),
        ),
        AgentTaskSpec(
            task_id="fin_mp_pack_back",
            domain="finance",
            stress_category="minimal_pair",
            spoken_prompt="Send the thick pack to the back entrance",
            expected_call=ToolCall(
                "route_delivery", {"package": "thick pack", "drop_point": "back"}
            ),
            critical_slot_tokens=("thick", "pack", "back"),
        ),
        # =====================================================================
        # DOMAIN 4: DAILY LIFE / BROWSER / OS (8 tasks)
        # =====================================================================
        AgentTaskSpec(
            task_id="daily_ctrl_gmail",
            domain="daily",
            stress_category="control",
            spoken_prompt="Open Gmail in a new tab",
            expected_call=ToolCall("browser_open_tab", {"site": "gmail"}),
            critical_slot_tokens=("gmail",),
        ),
        AgentTaskSpec(
            task_id="daily_ctrl_alarm",
            domain="daily",
            stress_category="control",
            spoken_prompt="Set an alarm for seven in the morning",
            expected_call=ToolCall("set_alarm", {"hour": 7, "period": "am"}),
            critical_slot_tokens=("seven", "morning"),
        ),
        AgentTaskSpec(
            task_id="daily_coda_flights",
            domain="daily",
            stress_category="coda_cluster",
            spoken_prompt="Filter nonstop flights and show direct desks",
            expected_call=ToolCall(
                "filter_results", {"nonstop": True, "category": "flights"}
            ),
            critical_slot_tokens=("flights", "nonstop"),
        ),
        AgentTaskSpec(
            task_id="daily_coda_scripts",
            domain="daily",
            stress_category="coda_cluster",
            spoken_prompt="Run the build tests and archive the scripts",
            expected_call=ToolCall(
                "run_pipeline", {"action": "tests", "archive_target": "scripts"}
            ),
            critical_slot_tokens=("tests", "scripts"),
        ),
        AgentTaskSpec(
            task_id="daily_dental_room",
            domain="daily",
            stress_category="dental_fricative",
            spoken_prompt="Book the third room on Thursday at three",
            expected_call=ToolCall(
                "book_room", {"room_index": 3, "day": "thursday", "hour": 3}
            ),
            critical_slot_tokens=("third", "thursday", "three"),
        ),
        AgentTaskSpec(
            task_id="daily_dental_path",
            domain="daily",
            stress_category="dental_fricative",
            spoken_prompt="Copy both files to the auth path",
            expected_call=ToolCall(
                "copy_files", {"scope": "both", "destination": "auth path"}
            ),
            critical_slot_tokens=("both", "auth", "path"),
        ),
        AgentTaskSpec(
            task_id="daily_mp_sheet",
            domain="daily",
            stress_category="minimal_pair",
            spoken_prompt="Open the budget sheet and lock column three",
            expected_call=ToolCall(
                "edit_spreadsheet", {"doc": "budget sheet", "lock_col": 3}
            ),
            critical_slot_tokens=("sheet", "three"),
        ),
        AgentTaskSpec(
            task_id="daily_mp_tasks_vs_tax",
            domain="daily",
            stress_category="minimal_pair",
            spoken_prompt="Open the tasks dashboard for this week",
            expected_call=ToolCall(
                "open_dashboard", {"section": "tasks", "window": "week"}
            ),
            critical_slot_tokens=("tasks", "this"),
        ),
    ]
