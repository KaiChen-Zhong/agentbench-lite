"""Layer 2 StateGrader: Sandbox terminal state verification (pytest / SQLite Diff / DOM Selectors)."""

from __future__ import annotations

import json
import math
import time
from typing import Any

from bs4 import BeautifulSoup

from agentbench.environments.api_env import APIToolEnvironment
from agentbench.environments.base import BaseTaskEnvironment
from agentbench.environments.coding_env import CodingEnvironment
from agentbench.sandbox.base import BaseSandbox
from agentbench.schemas.report import LayerGradeResult
from agentbench.schemas.task import TaskSpec


class StateGrader:
    """Verifies objective post-execution environment state across Coding, API, and Web tasks."""

    async def grade(
        self,
        task: TaskSpec,
        sandbox: BaseSandbox,
        env: BaseTaskEnvironment,
    ) -> LayerGradeResult:
        t0 = time.perf_counter()
        checks = task.reference.state_checks
        failures: list[str] = []
        sub_scores: list[float] = []

        # 1. Coding Scenario: Protected file anti-tampering + held-out tests + pytest
        if task.scenario == "coding" or checks.pytest_args or task.environment.held_out_test_files:
            if isinstance(env, CodingEnvironment):
                tampered = env.verify_protected_files_intact()
                if tampered:
                    failures.append(f"Protected test files tampered: {', '.join(tampered)}")
                    sub_scores.append(0.0)

            # Mount held-out test suite right before grading so Agent could never inspect it
            for rel_path, content in task.environment.held_out_test_files.items():
                dest = sandbox.resolve_safe_path(rel_path)
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(content, encoding="utf-8")

            if not failures:
                args = checks.pytest_args or ["-q"]
                cmd_res = await sandbox.exec_command(["pytest", *args], timeout_sec=15.0)
                if cmd_res.exit_code == 0:
                    sub_scores.append(1.0)
                else:
                    sub_scores.append(0.0)
                    tail = (cmd_res.stdout + "\n" + cmd_res.stderr).strip()[-400:]
                    failures.append(f"Pytest failed (exit={cmd_res.exit_code}): {tail}")

        # 2. File content assertions
        for fa in checks.file_assertions:
            p = sandbox.resolve_safe_path(fa.path)
            if not p.exists():
                failures.append(f"Expected file missing: {fa.path}")
                sub_scores.append(0.0)
                continue
            txt = p.read_text(encoding="utf-8")
            missing = [s for s in fa.must_contain if s not in txt]
            if missing:
                failures.append(f"File {fa.path} missing snippets: {missing}")
                sub_scores.append(0.0)
            else:
                sub_scores.append(1.0)

        # 3. API Tool Scenario: SQLite terminal table state Diff assertions
        if checks.db_assertions and isinstance(env, APIToolEnvironment):
            for db_check in checks.db_assertions:
                try:
                    actual_rows = env.run_sql_query(db_check.query)
                    if self._rows_equal(actual_rows, db_check.expected_rows):
                        sub_scores.append(1.0)
                    else:
                        sub_scores.append(0.0)
                        failures.append(
                            f"DB mismatch on [{db_check.description or db_check.query}]: "
                            f"expected={db_check.expected_rows}, actual={actual_rows}"
                        )
                except Exception as exc:
                    sub_scores.append(0.0)
                    failures.append(f"DB assertion SQL error: {exc}")

        # 4. Web Browser Scenario: DOM tree & submitted form assertions
        if checks.dom_assertions or checks.submitted_form_assertions:
            dom_file = sandbox.root_dir / ".sandbox_dom_terminal.json"
            if not dom_file.exists():
                failures.append("Terminal DOM snapshot missing")
                sub_scores.append(0.0)
            else:
                dom_state = json.loads(dom_file.read_text(encoding="utf-8"))
                pages_html: dict[str, str] = dom_state.get("pages", {})
                current_url: str = dom_state.get("current_url", "")
                submissions: list[dict[str, Any]] = dom_state.get("submitted_forms", [])

                for dom_check in checks.dom_assertions:
                    target_url = dom_check.page_url or current_url
                    html = pages_html.get(target_url, "")
                    soup = BeautifulSoup(html, "html.parser")
                    el = soup.select_one(dom_check.selector)
                    if not dom_check.must_exist:
                        ok = el is None
                        sub_scores.append(1.0 if ok else 0.0)
                        if not ok:
                            failures.append(f"Element {dom_check.selector} should not exist")
                        continue

                    if el is None:
                        sub_scores.append(0.0)
                        failures.append(
                            f"DOM element not found: {dom_check.selector} on {target_url}"
                        )
                        continue

                    if dom_check.expected_value is not None:
                        actual_val = (
                            str(el.get(dom_check.attribute, ""))
                            if dom_check.attribute
                            else el.get_text(strip=True)
                        )
                        if dom_check.expected_value in actual_val or actual_val == dom_check.expected_value:
                            sub_scores.append(1.0)
                        else:
                            sub_scores.append(0.0)
                            failures.append(
                                f"DOM mismatch on {dom_check.selector}: "
                                f"expected '{dom_check.expected_value}', got '{actual_val}'"
                            )
                    else:
                        sub_scores.append(1.0)

                if checks.submitted_form_assertions:
                    if not submissions:
                        sub_scores.append(0.0)
                        failures.append("No form was submitted during web session")
                    else:
                        last_payload = submissions[-1].get("payload", {})
                        mismatches = []
                        for k, exp_v in checks.submitted_form_assertions.items():
                            if str(last_payload.get(k, "")) != str(exp_v):
                                mismatches.append(f"{k}: expected '{exp_v}', got '{last_payload.get(k)}'")
                        if mismatches:
                            sub_scores.append(0.0)
                            failures.append(f"Submitted form mismatch: {', '.join(mismatches)}")
                        else:
                            sub_scores.append(1.0)

        passed = len(failures) == 0
        score = sum(sub_scores) / len(sub_scores) if sub_scores else (1.0 if passed else 0.0)

        return LayerGradeResult(
            layer="state",
            passed=passed,
            score=round(score, 4),
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            reason="All terminal state assertions passed" if passed else "; ".join(failures),
            details={"failures": failures, "num_assertions": len(sub_scores)},
        )

    @staticmethod
    def _rows_equal(actual: list[list[Any]], expected: list[list[Any]]) -> bool:
        if len(actual) != len(expected):
            return False
        for r_act, r_exp in zip(actual, expected):
            if len(r_act) != len(r_exp):
                return False
            for a, b in zip(r_act, r_exp):
                if isinstance(a, (int, float)) and isinstance(b, (int, float)):
                    if not math.isclose(float(a), float(b), abs_tol=1e-3):
                        return False
                elif str(a) != str(b):
                    return False
        return True
