"""Layer 4 Calibrated LLM-as-a-Judge Grader with Checklist Rubrics, Pairwise Swap & Content Cache."""

from __future__ import annotations

import hashlib
import json
import time
from typing import Any

import httpx

from agentbench.config import HarnessConfig
from agentbench.schemas.report import LayerGradeResult
from agentbench.schemas.task import RubricItem, TaskSpec
from agentbench.schemas.trace import AgentTrace


class LLMJudgeGrader:
    """
    Structured Checklist LLM-as-a-Judge with:
    1. Content-addressed response cache (eliminates redundant API calls on identical outputs)
    2. Optional Pairwise Position-Swap verification to mitigate position bias
    3. Offline calibrated rubric evaluator fallback when no external API key is set
    """

    def __init__(
        self,
        config: HarnessConfig,
        openai_client: Any | None = None,
        judgelab_client: Any | None = None,
    ) -> None:
        self.config = config
        self._client = openai_client
        self._judgelab_client = judgelab_client
        self._cache: dict[str, LayerGradeResult] = {}

    def _get_client(self) -> Any | None:
        if self._client is not None:
            return self._client
        if self.config.openai_api_key:
            from openai import AsyncOpenAI

            self._client = AsyncOpenAI(
                api_key=self.config.openai_api_key,
                base_url=self.config.openai_base_url,
            )
            return self._client
        return None

    async def grade(self, task: TaskSpec, trace: AgentTrace) -> LayerGradeResult:
        t0 = time.perf_counter()
        rubric = task.reference.llm_rubric
        if not rubric.enabled or not rubric.checklist:
            return LayerGradeResult(
                layer="llm_judge",
                passed=True,
                score=1.0,
                skipped=True,
                latency_ms=0.0,
                reason="LLM Rubric disabled for deterministic task",
            )

        cache_key = hashlib.sha256(
            json.dumps(
                {
                    "task_id": task.task_id,
                    "answer": trace.final_answer,
                    "checklist": [c.model_dump() for c in rubric.checklist],
                },
                sort_keys=True,
                ensure_ascii=False,
            ).encode("utf-8")
        ).hexdigest()

        if cache_key in self._cache:
            cached = self._cache[cache_key]
            return cached.model_copy(update={"details": {**cached.details, "cache_hit": True}})

        # Priority 1: Delegate to JudgeLab calibrated cascade backend (in-process or HTTP)
        if self._judgelab_client is not None or self.config.judgelab_url:
            jl_res = await self._evaluate_via_judgelab(task, trace, t0)
            if jl_res is not None:
                self._cache[cache_key] = jl_res
                return jl_res

        client = self._get_client()
        if client is not None:
            item_scores, mode = await self._evaluate_via_llm_api(client, task, trace)
        else:
            item_scores, mode = self._evaluate_calibrated_heuristic(
                rubric.checklist, trace.final_answer, rubric.reference_answer
            )

        total_weight = sum(item.weight for item in rubric.checklist) or 1.0
        weighted_sum = sum(
            item.weight * item_scores.get(item.id, 0.0) for item in rubric.checklist
        )
        final_score = round(weighted_sum / total_weight, 4)
        passed = final_score >= rubric.pass_threshold

        res = LayerGradeResult(
            layer="llm_judge",
            passed=passed,
            score=final_score,
            skipped=False,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            reason=(
                f"Rubric score {final_score:.2f} >= {rubric.pass_threshold:.2f} ({mode})"
                if passed
                else f"Rubric score {final_score:.2f} below threshold {rubric.pass_threshold:.2f} ({mode})"
            ),
            details={"mode": mode, "item_scores": item_scores, "cache_hit": False},
        )
        self._cache[cache_key] = res
        return res

    async def _evaluate_via_judgelab(
        self,
        task: TaskSpec,
        trace: AgentTrace,
        t0: float,
    ) -> LayerGradeResult | None:
        """Delegate Layer 4 LLM-as-a-Judge grading to JudgeLab's calibrated cascaded endpoint."""
        rubric = task.reference.llm_rubric
        try:
            if self._judgelab_client is not None:
                if hasattr(self._judgelab_client, "grade"):
                    payload = await self._judgelab_client.grade(
                        task.instruction.prompt,
                        trace.final_answer,
                        task_id=task.task_id,
                    )
                else:
                    payload = await self._judgelab_client.score(
                        task.instruction.prompt,
                        trace.final_answer,
                        rubric_id=self.config.judgelab_rubric_id,
                    )
            else:
                assert self.config.judgelab_url is not None
                async with httpx.AsyncClient(timeout=20.0) as http:
                    resp = await http.post(
                        f"{self.config.judgelab_url.rstrip('/')}/api/v1/judge/score",
                        json={
                            "prompt": task.instruction.prompt,
                            "response": trace.final_answer,
                            "rubric_id": self.config.judgelab_rubric_id,
                        },
                    )
                    resp.raise_for_status()
                    payload = resp.json()

            score = float(payload.get("score", 0.0))
            passed = score >= rubric.pass_threshold
            tier = str(payload.get("tier", "tier1"))
            return LayerGradeResult(
                layer="llm_judge",
                passed=passed,
                score=round(score, 4),
                skipped=False,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                reason=(
                    f"JudgeLab ({tier}) score {score:.2f} >= {rubric.pass_threshold:.2f}"
                    if passed
                    else f"JudgeLab ({tier}) score {score:.2f} below threshold {rubric.pass_threshold:.2f}"
                ),
                details={
                    "mode": f"judgelab_calibrated_cascade:{tier}",
                    "judgelab_delegated": True,
                    "score_1_to_5": payload.get("score_1_to_5"),
                    "tier": tier,
                    "tier1_confidence": payload.get("tier1_confidence"),
                    "tier2_confidence": payload.get("tier2_confidence"),
                    "cost_usd": payload.get("cost_usd", 0.0),
                    "cache_hit": False,
                },
            )
        except Exception:
            # Graceful fallback to local/direct judge if JudgeLab server is offline
            return None

    @staticmethod
    def _parse_json_scores(raw_text: str) -> dict[str, float]:
        txt = (raw_text or "").strip()
        if txt.startswith("```"):
            txt = txt.strip("`")
            if txt.lower().startswith("json"):
                txt = txt[4:].strip()
        start = txt.find("{")
        end = txt.rfind("}")
        if start != -1 and end != -1:
            txt = txt[start : end + 1]
        data = json.loads(txt or "{}")
        out: dict[str, float] = {}
        for k, v in data.get("scores", {}).items():
            try:
                out[k] = max(0.0, min(1.0, float(v)))
            except (TypeError, ValueError):
                out[k] = 0.0
        return out

    async def _evaluate_via_llm_api(
        self,
        client: Any,
        task: TaskSpec,
        trace: AgentTrace,
    ) -> tuple[dict[str, float], str]:
        rubric = task.reference.llm_rubric
        checklist_desc = "\n".join(
            f"- {item.id} (weight={item.weight}): {item.description}"
            for item in rubric.checklist
        )
        prompt = (
            "You are an impartial QA Evaluator. Grade the Agent's final response strictly against "
            "each checklist criterion on [0.0, 1.0]. Penalize fabricated promises, missing required IDs/amounts, "
            "policy violations, or empty/terse answers. Output valid JSON: "
            '{"scores": {"<id>": <float>}, "rationale": "<short string>"}.\n\n'
            f"[Task Prompt]\n{task.instruction.prompt}\n\n"
            f"[Reference Answer]\n{rubric.reference_answer or 'N/A'}\n\n"
            f"[Checklist]\n{checklist_desc}\n\n"
            f"[Agent Final Answer]\n{trace.final_answer}"
        )
        resp = await client.chat.completions.create(
            model=self.config.judge_model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            response_format={"type": "json_object"},
        )
        scores_A = self._parse_json_scores(resp.choices[0].message.content or "{}")

        # Optional Pairwise Position-Swap pass when reference_answer exists
        if self.config.judge_pairwise_swap and rubric.reference_answer:
            swap_prompt = (
                "Compare Response_1 (Candidate) and Response_2 (Reference) in reversed presentation order "
                "to eliminate position bias. Penalize fabricated promises, missing required IDs/amounts, "
                "or policy violations. Score Candidate on each checklist item [0.0, 1.0] as JSON "
                '{"scores": {"<id>": <float>}}.\n\n'
                f"[Agent Candidate]\n{trace.final_answer}\n\n"
                f"[Reference]\n{rubric.reference_answer}\n\n"
                f"[Checklist]\n{checklist_desc}"
            )
            resp_B = await client.chat.completions.create(
                model=self.config.judge_model,
                messages=[{"role": "user", "content": swap_prompt}],
                temperature=0.0,
                response_format={"type": "json_object"},
            )
            scores_B = self._parse_json_scores(resp_B.choices[0].message.content or "{}")
            averaged = {
                item.id: round(0.5 * (scores_A.get(item.id, 0.0) + scores_B.get(item.id, 0.0)), 4)
                for item in rubric.checklist
            }
            return averaged, f"llm_api_debiased:{self.config.judge_model}"

        return scores_A, f"llm_api:{self.config.judge_model}"

    @staticmethod
    def _evaluate_calibrated_heuristic(
        checklist: list[RubricItem],
        answer: str,
        reference_answer: str | None,
    ) -> tuple[dict[str, float], str]:
        """Deterministic offline checklist scorer calibrated on factual & structural coverage."""
        ans_lower = (answer or "").strip().lower()
        scores: dict[str, float] = {}
        for item in checklist:
            if not ans_lower:
                scores[item.id] = 0.0
                continue

            if any(bad.lower() in ans_lower for bad in item.forbidden_keywords_hint):
                scores[item.id] = 0.0
                continue

            if item.required_keywords_hint:
                matched = sum(1 for kw in item.required_keywords_hint if kw.lower() in ans_lower)
                kw_score = matched / len(item.required_keywords_hint)
            elif reference_answer:
                ref_tokens = {t for t in reference_answer.lower().split() if len(t) > 2}
                if ref_tokens:
                    overlap = sum(1 for t in ref_tokens if t in ans_lower)
                    kw_score = min(1.0, overlap / max(1, int(len(ref_tokens) * 0.6)))
                else:
                    kw_score = 1.0 if len(ans_lower) >= 12 else 0.5
            else:
                kw_score = 1.0 if len(ans_lower) >= 15 else 0.5

            # Penalize overly terse truncated answers lacking clear explanation
            completeness_factor = 1.0 if len(answer.strip()) >= 18 else 0.6
            scores[item.id] = round(min(1.0, kw_score * completeness_factor), 4)

        return scores, "calibrated_offline_rubric"
