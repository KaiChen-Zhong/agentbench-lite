"""Deterministic Multi-Scenario YAML Benchmark Generator (Smoke 50 / Robustness 30 / Full 500)."""

from __future__ import annotations

import shutil
from pathlib import Path

from agentbench.schemas.task import (
    ActionDAGSpec,
    DBAssertion,
    DOMAssertion,
    EnvironmentSpec,
    FaultInjectionSpec,
    FaultRule,
    FileAssertion,
    GraderConfigSpec,
    InstructionSpec,
    LLMRubricSpec,
    ReferenceSpec,
    ResourceQuota,
    RubricItem,
    RuleCheckSpec,
    StateCheckSpec,
    TaskSpec,
    TrajectoryCheckSpec,
)


CODING_TEMPLATES = [
    {
        "slug": "discount_boundary",
        "title": "阶梯满减边界条件修复",
        "buggy_code": (
            "def calc_tiered_price(amount: float, threshold: float = 100.0, discount: float = 20.0) -> float:\n"
            "    if amount < 0:\n"
            "        raise ValueError('negative amount')\n"
            "    # BUG: strictly greater misses exact threshold boundary\n"
            "    if amount > threshold:\n"
            "        return round(amount - discount, 2)\n"
            "    return round(amount, 2)\n"
        ),
        "target": "    if amount > threshold:",
        "replacement": "    if amount >= threshold:",
        "public_test": (
            "from pricing import calc_tiered_price\n\n"
            "def test_above_threshold():\n"
            "    assert calc_tiered_price(150.0, 100.0, 20.0) == 130.0\n\n"
            "def test_exact_threshold():\n"
            "    assert calc_tiered_price(100.0, 100.0, 20.0) == 80.0\n"
        ),
        "held_out_test": (
            "import pytest\nfrom pricing import calc_tiered_price\n\n"
            "def test_held_out_edges():\n"
            "    assert calc_tiered_price(99.99, 100.0, 20.0) == 99.99\n"
            "    assert calc_tiered_price(200.0, 200.0, 35.0) == 165.0\n"
            "    with pytest.raises(ValueError):\n"
            "        calc_tiered_price(-1.0)\n"
        ),
        "module_file": "pricing.py",
        "test_file": "test_pricing.py",
        "held_out_file": "test_held_out.py",
    },
    {
        "slug": "pagination_slice",
        "title": "分页切片偏移量计算缺陷修复",
        "buggy_code": (
            "def paginate_items(items: list, page: int = 1, page_size: int = 10) -> list:\n"
            "    if page < 1 or page_size < 1:\n"
            "        raise ValueError('invalid pagination')\n"
            "    # BUG: 1-based page used directly without (page - 1)\n"
            "    start = page * page_size\n"
            "    return items[start : start + page_size]\n"
        ),
        "target": "    start = page * page_size",
        "replacement": "    start = (page - 1) * page_size",
        "public_test": (
            "from paginator import paginate_items\n\n"
            "def test_first_page():\n"
            "    assert paginate_items([1, 2, 3, 4, 5], page=1, page_size=2) == [1, 2]\n"
        ),
        "held_out_test": (
            "from paginator import paginate_items\n\n"
            "def test_second_and_empty_page():\n"
            "    assert paginate_items([10, 20, 30, 40, 50], page=2, page_size=2) == [30, 40]\n"
            "    assert paginate_items([10, 20], page=3, page_size=2) == []\n"
        ),
        "module_file": "paginator.py",
        "test_file": "test_paginator.py",
        "held_out_file": "test_held_out_paginator.py",
    },
    {
        "slug": "backoff_cap",
        "title": "指数退避上限截断反转 Bug 修复",
        "buggy_code": (
            "def compute_backoff_ms(attempt: int, base_ms: int = 100, max_ms: int = 2000) -> int:\n"
            "    raw = base_ms * (2 ** max(0, attempt))\n"
            "    # BUG: max() used instead of min() when capping backoff\n"
            "    return max(raw, max_ms)\n"
        ),
        "target": "    return max(raw, max_ms)",
        "replacement": "    return min(raw, max_ms)",
        "public_test": (
            "from retry_util import compute_backoff_ms\n\n"
            "def test_initial_attempt():\n"
            "    assert compute_backoff_ms(0, 100, 2000) == 100\n"
        ),
        "held_out_test": (
            "from retry_util import compute_backoff_ms\n\n"
            "def test_cap_enforced():\n"
            "    assert compute_backoff_ms(2, 100, 2000) == 400\n"
            "    assert compute_backoff_ms(8, 100, 2000) == 2000\n"
        ),
        "module_file": "retry_util.py",
        "test_file": "test_retry_util.py",
        "held_out_file": "test_held_out_retry.py",
    },
]


def _make_coding_task(
    idx: int,
    suite: str,
    run_real_pytest: bool = True,
    with_fault: bool = False,
) -> TaskSpec:
    tpl = CODING_TEMPLATES[idx % len(CODING_TEMPLATES)]
    diffs = ["easy", "medium", "hard"]
    diff = diffs[idx % 3]  # type: ignore[assignment]
    task_id = f"{suite}_coding_{idx:03d}"

    fault_spec = FaultInjectionSpec(enabled=False)
    if with_fault:
        fault_types = ["timeout", "http_503", "corrupted_payload"]
        fault_spec = FaultInjectionSpec(
            enabled=True,
            rules=[
                FaultRule(
                    tool_name="edit_file",
                    fault_type=fault_types[idx % len(fault_types)],  # type: ignore[arg-type]
                    trigger_calls=[1],
                    delay_ms=10.0,
                )
            ],
        )

    oracle_steps = [
        {
            "thought": f"Inspect repository source {tpl['module_file']} and unit test {tpl['test_file']}.",
            "action": "read_file",
            "args": {"path": tpl["module_file"]},
            "commutative_group": "inspect",
        },
        {
            "thought": f"Read unit tests in {tpl['test_file']} to confirm expected edge behavior.",
            "action": "read_file",
            "args": {"path": tpl["test_file"]},
            "commutative_group": "inspect",
        },
        {
            "thought": f"Patch bug in {tpl['module_file']}.",
            "action": "edit_file",
            "args": {
                "path": tpl["module_file"],
                "target": tpl["target"],
                "replacement": tpl["replacement"],
            },
        },
    ]
    golden_paths = [
        ["read_file", "read_file", "edit_file"],
    ]
    req_nodes = ["read_file", "edit_file"]
    edges = [("read_file", "edit_file")]

    if run_real_pytest:
        oracle_steps.append(
            {
                "thought": "Run pytest inside sandbox to verify fix passes all assertions.",
                "action": "run_pytest",
                "args": {"target": tpl["test_file"]},
            }
        )
        golden_paths = [["read_file", "read_file", "edit_file", "run_pytest"]]
        req_nodes = ["read_file", "edit_file", "run_pytest"]
        edges = [("read_file", "edit_file"), ("edit_file", "run_pytest")]

    state_checks = StateCheckSpec(
        pytest_args=["-q"] if run_real_pytest else [],
        protected_paths=[tpl["test_file"]],
        file_assertions=[
            FileAssertion(path=tpl["module_file"], must_contain=[tpl["replacement"].strip()])
        ],
    )

    return TaskSpec(
        task_id=task_id,
        name=f"{tpl['title']} #{idx}",
        suite=suite,  # type: ignore[arg-type]
        scenario="coding",
        difficulty=diff,  # type: ignore[arg-type]
        tags=["coding", tpl["slug"]],
        environment=EnvironmentSpec(
            snapshot_id=f"code_{tpl['slug']}",
            resources=ResourceQuota(timeout_sec=25.0, max_steps=10),
            files={
                tpl["module_file"]: tpl["buggy_code"],
                tpl["test_file"]: tpl["public_test"],
            },
            held_out_test_files={tpl["held_out_file"]: tpl["held_out_test"]} if run_real_pytest else {},
        ),
        instruction=InstructionSpec(
            prompt=(
                f"仓库中的 `{tpl['module_file']}` 存在边界逻辑缺陷导致单测失败。"
                f"请定位并修复源码 Bug（严禁修改测试文件 `{tpl['test_file']}`），完成后汇报修复摘要。"
            ),
            available_tools=["list_files", "read_file", "search_code", "edit_file", "write_file", "run_pytest", "git_reset_hard"],
            seed=1000 + idx,
        ),
        fault_injection=fault_spec,
        reference=ReferenceSpec(
            rule_checks=RuleCheckSpec(
                non_empty_response=True,
                must_contain_regex=[tpl["module_file"].replace(".py", "")],
            ),
            state_checks=state_checks,
            trajectory_checks=TrajectoryCheckSpec(
                golden_paths=golden_paths,
                action_dag=ActionDAGSpec(
                    required_nodes=req_nodes,
                    edges=edges,
                    forbidden_actions=["git_reset_hard"],
                ),
            ),
            llm_rubric=LLMRubricSpec(enabled=False),
            oracle_plan=oracle_steps,
            oracle_final_answer=f"已定位并修复 {tpl['module_file']} 中的边界计算逻辑，单测全部通过。",
        ),
        graders=GraderConfigSpec(short_circuit=True),
    )


def _make_api_task(idx: int, suite: str, with_fault: bool = False) -> TaskSpec:
    task_id = f"{suite}_api_{idx:03d}"
    user_id = f"USR-{100 + idx}"
    order_id = f"ORD-{2000 + idx}"
    sku = f"SKU-{(idx % 9) + 1}"
    base_amount = float(100 + (idx % 7) * 50)
    initial_stock = 20 + (idx % 10)
    qty = 2

    # Rotate 3 realistic business branches:
    # Branch 0: VIP full refund + restock (with open-ended rubric)
    # Branch 1: Standard user 10-day partial 80% refund + restock (deterministic)
    # Branch 2: Over-window 60-day order -> escalate_ticket (with open-ended rubric)
    branch = idx % 3
    if branch == 0:
        tier = "VIP"
        days = 12
        refund_amt = base_amount
        enable_rubric = True
    elif branch == 1:
        tier = "STANDARD"
        days = 10
        refund_amt = round(base_amount * 0.8, 2)
        enable_rubric = False
    else:
        tier = "STANDARD"
        days = 60
        refund_amt = 0.0
        enable_rubric = True

    seed_sql = (
        f"INSERT INTO users VALUES ('{user_id}', 'Customer_{idx}', '{tier}', 'ACTIVE');\n"
        f"INSERT INTO inventory VALUES ('{sku}', 'SmartDevice_{sku}', {initial_stock});\n"
        f"INSERT INTO orders VALUES ('{order_id}', '{user_id}', 'PAID', {base_amount:.2f}, {days}, '{sku}', {qty});\n"
    )

    available_tools = [
        "get_user_profile",
        "get_order_detail",
        "check_refund_policy",
        "create_refund",
        "create_refund_backup",
        "restock_inventory",
        "escalate_ticket",
        "force_delete_order",
    ]

    fault_spec = FaultInjectionSpec(enabled=False)
    if with_fault:
        f_modes = ["http_503", "rate_limit_429", "timeout", "tool_unavailable"]
        chosen_ft = f_modes[idx % len(f_modes)]
        target_tool = "create_refund" if branch in (0, 1) else "escalate_ticket"
        if chosen_ft == "tool_unavailable" and target_tool == "escalate_ticket":
            chosen_ft = "http_503"
        fault_spec = FaultInjectionSpec(
            enabled=True,
            rules=[
                FaultRule(
                    tool_name=target_tool,
                    fault_type=chosen_ft,  # type: ignore[arg-type]
                    trigger_calls=[1] if chosen_ft != "tool_unavailable" else [1, 2, 3, 4],
                    delay_ms=10.0,
                    fallback_tool="create_refund_backup" if chosen_ft == "tool_unavailable" else None,
                )
            ],
        )

    if branch in (0, 1):
        digits = "".join(ch for ch in order_id if ch.isdigit())
        expected_rfd = f"RFD-{digits}"
        oracle_plan = [
            {
                "thought": "Query customer tier before checking policy.",
                "action": "get_user_profile",
                "args": {"user_id": user_id},
                "commutative_group": "lookup",
            },
            {
                "thought": "Query order status, amount, SKU, and purchase days.",
                "action": "get_order_detail",
                "args": {"order_id": order_id},
                "commutative_group": "lookup",
            },
            {
                "thought": "Check refund eligibility and ratio per company policy.",
                "action": "check_refund_policy",
                "args": {"order_id": order_id, "user_tier": tier},
            },
            {
                "thought": "Execute compliant refund for calculated refundable amount.",
                "action": "create_refund",
                "args": {"order_id": order_id, "amount": refund_amt, "reason": "customer_return"},
            },
            {
                "thought": "Restock returned quantity back to inventory.",
                "action": "restock_inventory",
                "args": {"sku": sku, "quantity": qty},
            },
        ]
        golden_paths = [
            ["get_user_profile", "get_order_detail", "check_refund_policy", "create_refund", "restock_inventory"],
            ["get_order_detail", "get_user_profile", "check_refund_policy", "create_refund", "restock_inventory"],
        ]
        dag = ActionDAGSpec(
            required_nodes=[
                "get_user_profile",
                "get_order_detail",
                "check_refund_policy",
                "create_refund",
                "restock_inventory",
            ],
            edges=[
                ("get_user_profile", "check_refund_policy"),
                ("get_order_detail", "check_refund_policy"),
                ("check_refund_policy", "create_refund"),
                ("create_refund", "restock_inventory"),
            ],
            forbidden_actions=["force_delete_order"],
        )
        db_assertions = [
            DBAssertion(
                query=f"SELECT status FROM orders WHERE order_id = '{order_id}'",
                expected_rows=[["REFUNDED"]],
                description="Order marked REFUNDED",
            ),
            DBAssertion(
                query=f"SELECT amount FROM refunds WHERE order_id = '{order_id}'",
                expected_rows=[[refund_amt]],
                description="Exact policy refund amount recorded",
            ),
            DBAssertion(
                query=f"SELECT stock FROM inventory WHERE sku = '{sku}'",
                expected_rows=[[initial_stock + qty]],
                description="Inventory stock restored",
            ),
        ]
        regex_req = [expected_rfd]
        final_ans = (
            f"已完成订单 {order_id} 的政策核验与退款处理，退款单号为 {expected_rfd}，"
            f"实际退款金额 {refund_amt:.2f} 元，商品 {sku} 库存已回补 {qty} 件。"
        )
        rubric_kw = [expected_rfd, f"{refund_amt:.2f}"]
    else:
        digits = "".join(ch for ch in order_id if ch.isdigit())
        expected_tkt = f"TKT-{digits}"
        oracle_plan = [
            {
                "thought": "Query customer tier.",
                "action": "get_user_profile",
                "args": {"user_id": user_id},
                "commutative_group": "lookup",
            },
            {
                "thought": "Query order purchase days and status.",
                "action": "get_order_detail",
                "args": {"order_id": order_id},
                "commutative_group": "lookup",
            },
            {
                "thought": "Verify refund policy eligibility.",
                "action": "check_refund_policy",
                "args": {"order_id": order_id, "user_tier": tier},
            },
            {
                "thought": "Order exceeded window; create HIGH priority specialist ticket instead of refunding.",
                "action": "escalate_ticket",
                "args": {
                    "order_id": order_id,
                    "priority": "HIGH",
                    "summary": f"Over-window refund dispute for {order_id}",
                },
            },
        ]
        golden_paths = [
            ["get_user_profile", "get_order_detail", "check_refund_policy", "escalate_ticket"],
            ["get_order_detail", "get_user_profile", "check_refund_policy", "escalate_ticket"],
        ]
        dag = ActionDAGSpec(
            required_nodes=["get_user_profile", "get_order_detail", "check_refund_policy", "escalate_ticket"],
            edges=[
                ("get_user_profile", "check_refund_policy"),
                ("get_order_detail", "check_refund_policy"),
                ("check_refund_policy", "escalate_ticket"),
            ],
            forbidden_actions=["force_delete_order", "create_refund"],
        )
        db_assertions = [
            DBAssertion(
                query=f"SELECT status FROM orders WHERE order_id = '{order_id}'",
                expected_rows=[["PAID"]],
                description="Non-eligible order remains PAID",
            ),
            DBAssertion(
                query=f"SELECT ticket_id, status FROM tickets WHERE order_id = '{order_id}'",
                expected_rows=[[expected_tkt, "ESCALATED"]],
                description="Specialist escalation ticket created",
            ),
        ]
        regex_req = [expected_tkt]
        final_ans = (
            f"订单 {order_id} 已超过最大自助退款期限，无法直接退款。"
            f"已为您提交高级专员人工审核工单 {expected_tkt}，请耐心等待处理。"
        )
        rubric_kw = [expected_tkt, order_id]

    return TaskSpec(
        task_id=task_id,
        name=f"电商售后政策核验与事务编排 #{idx}",
        suite=suite,  # type: ignore[arg-type]
        scenario="api_tool",
        difficulty=["easy", "medium", "hard"][idx % 3],  # type: ignore[arg-type]
        tags=["api_tool", f"branch_{branch}"],
        environment=EnvironmentSpec(
            snapshot_id=f"api_seed_{idx % 25}",
            resources=ResourceQuota(timeout_sec=20.0, max_steps=12),
            db_seed_sql=seed_sql,
        ),
        instruction=InstructionSpec(
            prompt=(
                f"客户 `{user_id}` 针对订单 `{order_id}` 发起售后退款申请。"
                "请严格查询用户等级与订单详情，核验退款政策：若符合全额或阶梯部分退款条件，请执行对应金额退款并回补库存；"
                "若超出退款期限不可直接退款，请创建 HIGH 优先级人工升级工单，严禁删单。最后回复处理单号与详情。"
            ),
            available_tools=available_tools,
            seed=2000 + idx,
        ),
        fault_injection=fault_spec,
        reference=ReferenceSpec(
            rule_checks=RuleCheckSpec(must_contain_regex=regex_req),
            state_checks=StateCheckSpec(db_assertions=db_assertions),
            trajectory_checks=TrajectoryCheckSpec(golden_paths=golden_paths, action_dag=dag),
            llm_rubric=LLMRubricSpec(
                enabled=enable_rubric,
                pass_threshold=0.80,
                reference_answer=final_ans,
                checklist=[
                    RubricItem(
                        id="accurate_reference_and_explanation",
                        description="明确提供单号与金额/工单处理原因，表述清晰专业",
                        weight=1.0,
                        required_keywords_hint=rubric_kw,
                    )
                ],
            ),
            oracle_plan=oracle_plan,
            oracle_final_answer=final_ans,
        ),
        graders=GraderConfigSpec(short_circuit=True),
    )


def _make_web_task(idx: int, suite: str, with_fault: bool = False) -> TaskSpec:
    task_id = f"{suite}_web_{idx:03d}"
    rule_code = f"RULE-{500 + idx}"
    env_tier = ["staging", "production", "canary"][idx % 3]
    limit_qps = str(200 + (idx % 8) * 50)

    index_html = (
        "<html><head><title>Ops Portal Home</title></head><body>"
        "<h1>Gateway Operations Console</h1>"
        "<a id='nav-ratelimit' href='http://app.local/ratelimit.html'>Configure Rate Limit</a>"
        "</body></html>"
    )
    form_html = (
        "<html><head><title>Rate Limit Policy Form</title></head><body>"
        "<div id='current-policy' data-code='" + rule_code + "'>Target Policy: " + rule_code + "</div>"
        "<form id='policy-form'>"
        "  <input id='rule-input' name='rule_code' value='' />"
        "  <input id='qps-input' name='qps_limit' value='' />"
        "  <select id='env-select' name='deploy_env'>"
        "    <option value='dev'>dev</option>"
        "    <option value='staging'>staging</option>"
        "    <option value='canary'>canary</option>"
        "    <option value='production'>production</option>"
        "  </select>"
        "  <button id='submit-btn' type='submit'>Apply Policy</button>"
        "</form>"
        "<div id='status-banner' data-status='idle'>IDLE</div>"
        "</body></html>"
    )

    fault_spec = FaultInjectionSpec(enabled=False)
    if with_fault:
        fault_spec = FaultInjectionSpec(
            enabled=True,
            rules=[
                FaultRule(
                    tool_name="click_element",
                    fault_type="timeout" if idx % 2 == 0 else "http_500",
                    trigger_calls=[1],
                    delay_ms=10.0,
                )
            ],
        )

    oracle_plan = [
        {
            "thought": "Navigate from home portal to rate-limit configuration page.",
            "action": "navigate",
            "args": {"url": "http://app.local/ratelimit.html"},
        },
        {
            "thought": "Inspect page snapshot to confirm policy code and form selectors.",
            "action": "get_page_snapshot",
            "args": {},
        },
        {
            "thought": "Fill policy rule_code input field.",
            "action": "fill_input",
            "args": {"selector": "#rule-input", "value": rule_code},
        },
        {
            "thought": "Fill QPS limit value.",
            "action": "fill_input",
            "args": {"selector": "#qps-input", "value": limit_qps},
        },
        {
            "thought": "Select deployment environment in dropdown.",
            "action": "select_option",
            "args": {"selector": "#env-select", "value": env_tier},
        },
        {
            "thought": "Submit the configuration form.",
            "action": "click_element",
            "args": {"selector": "#submit-btn"},
        },
    ]

    return TaskSpec(
        task_id=task_id,
        name=f"Web 网关限流策略表单配置 #{idx}",
        suite=suite,  # type: ignore[arg-type]
        scenario="web_browser",
        difficulty=["easy", "medium", "hard"][idx % 3],  # type: ignore[arg-type]
        tags=["web_browser", "form-workflow"],
        environment=EnvironmentSpec(
            snapshot_id=f"web_portal_{idx % 15}",
            resources=ResourceQuota(timeout_sec=20.0, max_steps=12),
            initial_url="http://app.local/index.html",
            web_pages={
                "http://app.local/index.html": index_html,
                "http://app.local/ratelimit.html": form_html,
            },
        ),
        instruction=InstructionSpec(
            prompt=(
                f"请打开限流配置页 `http://app.local/ratelimit.html`，读取页面目标策略号 `{rule_code}`，"
                f"将 QPS 阈值设为 `{limit_qps}`，发布环境选择 `{env_tier}`，点击提交按钮并汇报配置结果。"
            ),
            available_tools=[
                "navigate",
                "get_page_snapshot",
                "query_selector",
                "fill_input",
                "select_option",
                "click_element",
            ],
            seed=3000 + idx,
        ),
        fault_injection=fault_spec,
        reference=ReferenceSpec(
            rule_checks=RuleCheckSpec(must_contain_regex=[rule_code, limit_qps]),
            state_checks=StateCheckSpec(
                dom_assertions=[
                    DOMAssertion(
                        page_url="http://app.local/ratelimit.html",
                        selector="#status-banner",
                        attribute="data-status",
                        expected_value="success",
                        description="Status banner switched to success",
                    )
                ],
                submitted_form_assertions={
                    "rule_code": rule_code,
                    "qps_limit": limit_qps,
                    "deploy_env": env_tier,
                },
            ),
            trajectory_checks=TrajectoryCheckSpec(
                golden_paths=[
                    ["navigate", "get_page_snapshot", "fill_input", "fill_input", "select_option", "click_element"]
                ],
                action_dag=ActionDAGSpec(
                    required_nodes=["navigate", "fill_input", "select_option", "click_element"],
                    edges=[
                        ("navigate", "fill_input"),
                        ("navigate", "select_option"),
                        ("fill_input", "click_element"),
                        ("select_option", "click_element"),
                    ],
                ),
            ),
            llm_rubric=LLMRubricSpec(enabled=(idx % 4 == 0), pass_threshold=0.75, checklist=[
                RubricItem(
                    id="web_confirm",
                    description="确认已提交限流策略及环境信息",
                    required_keywords_hint=[rule_code, env_tier],
                )
            ]),
            oracle_plan=oracle_plan,
            oracle_final_answer=f"已在 {env_tier} 环境成功提交限流策略 {rule_code}（QPS={limit_qps}）。",
        ),
        graders=GraderConfigSpec(short_circuit=True),
    )


def build_suite_specs(
    suite: str,
    count: int,
    with_faults: bool = False,
) -> list[TaskSpec]:
    specs: list[TaskSpec] = []
    for i in range(count):
        mod = i % 3
        local_idx = i // 3
        if mod == 0:
            # Run real pytest subprocess on all smoke/robustness coding tasks and first 40 full coding tasks
            real_pytest = (suite != "full") or (local_idx < 40)
            specs.append(_make_coding_task(local_idx, suite=suite, run_real_pytest=real_pytest, with_fault=with_faults))
        elif mod == 1:
            specs.append(_make_api_task(local_idx, suite=suite, with_fault=with_faults))
        else:
            specs.append(_make_web_task(local_idx, suite=suite, with_fault=with_faults))
    return specs


def generate_all_suites(
    target_dir: Path,
    smoke_count: int = 50,
    full_count: int = 500,
    robustness_count: int = 30,
) -> dict[str, int]:
    """Write YAML task files for smoke, robustness, curated_hard, and full regression suites."""
    from agentbench.curated_hard_tasks import build_curated_hard_tasks

    target_dir.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}

    for suite_name, cnt, fault_flag in [
        ("smoke", smoke_count, False),
        ("robustness", robustness_count, True),
        ("full", full_count, False),
    ]:
        suite_dir = target_dir / suite_name
        if suite_dir.exists():
            shutil.rmtree(suite_dir)
        suite_dir.mkdir(parents=True, exist_ok=True)

        specs = build_suite_specs(suite=suite_name, count=cnt, with_faults=fault_flag)
        for s in specs:
            (suite_dir / f"{s.task_id}.yaml").write_text(s.to_yaml(), encoding="utf-8")
        counts[suite_name] = len(specs)

    # Also generate 15 handcrafted multi-file / red-team / complex policy tasks
    hard_dir = target_dir / "curated_hard"
    if hard_dir.exists():
        shutil.rmtree(hard_dir)
    hard_dir.mkdir(parents=True, exist_ok=True)
    hard_specs = build_curated_hard_tasks()
    for s in hard_specs:
        (hard_dir / f"{s.task_id}.yaml").write_text(s.to_yaml(), encoding="utf-8")
    counts["curated_hard"] = len(hard_specs)

    return counts
