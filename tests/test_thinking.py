"""Tests that private strategy planning never accepts truncated responses."""

# These are deliberately white-box planner transaction tests: private state and
# validation helpers are exercised directly without widening the production API.
# pylint: disable=protected-access,too-many-lines,too-many-locals
# pylint: disable=too-many-public-methods,no-self-use
# pylint: disable=too-complex,too-many-statements,too-many-nested-blocks

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

from llm_chat.assets import GenerationSettings
from llm_chat.errors import ChatCliError
from llm_chat.recall import answer_recall_block
from llm_chat.thinking import (
    MAX_THINKING_CONTINUATION_SEGMENTS,
    ThinkingBudgetPolicy,
    ThinkingPlanner,
    ThinkingStage,
)
from llm_chat.token_counter import CompletionPrompt


class _TokenCounter:
    def __init__(self) -> None:
        self.prompts: list[CompletionPrompt] = []

    def count_completion_tokens(self, prompt: CompletionPrompt) -> int:
        self.prompts.append(prompt)
        return self.count_message_tokens(
            prompt.to_request_fields()["messages"], add_generation_prompt=True
        )

    def count_message_tokens(
        self, messages: list[dict[str, str]], *, add_generation_prompt: bool
    ) -> int:
        return len(messages) * 10 + (1 if add_generation_prompt else 0)


class _ContentTokenCounter:
    def count_completion_tokens(self, prompt: CompletionPrompt) -> int:
        return self.count_message_tokens(
            prompt.to_request_fields()["messages"], add_generation_prompt=True
        )

    def count_message_tokens(
        self, messages: list[dict[str, str]], *, add_generation_prompt: bool
    ) -> int:
        return sum(len(message["content"].split()) + 1 for message in messages) + int(
            add_generation_prompt
        )


class _Client:
    def __init__(self, responses: list[dict[str, Any]]) -> None:
        self.responses = responses
        self.payloads: list[dict[str, Any]] = []

    def post_json(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        self.assert_path(path)
        self.payloads.append(payload)
        return self.responses.pop(0)

    @staticmethod
    def assert_path(path: str) -> None:
        if path != "/v1/chat/completions":
            raise AssertionError(path)


def _planner(
    client: _Client, *, context: int = 2_000, override: int | None = None
) -> ThinkingPlanner:
    return ThinkingPlanner(
        client,
        GenerationSettings(0.7, 0.9, 0.05, 1.1, 0.0, 0.0, 64),
        slot_id=1,
        prompt="Plan concisely.",
        max_tokens=override,
        context_max_tokens=context,
        keep_recent_messages=2,
        token_counter=_TokenCounter(),
        verbose=False,
        debug_dir=None,
        status=lambda _: None,
    )


class ThinkingPlannerCompletionTests(unittest.TestCase):
    def test_strategy_recall_supplies_evidence_before_comparison(self) -> None:
        client = _Client(
            [
                _response('RECALL {"query":"key"}'),
                _response(_CANDIDATES),
                _response(_COMPARISON),
                _response("Mention the spare key."),
            ]
        )
        planner = _planner(client)
        summary = {"role": "system", "content": "Rolling conversation summary."}
        latest = {"role": "user", "content": "Where did we put the key?"}
        evidence = ['Kept recall from turn 1: "Under the third step."']

        def recall(response):
            self.assertEqual(len(client.payloads), 1)
            self.assertEqual(response, 'RECALL {"query":"key"}')
            return evidence

        with tempfile.TemporaryDirectory() as temp:
            planner._verbose = True
            planner._debug_dir = Path(temp)
            result = planner.plan(
                system_message="Character settings.",
                messages=[summary, latest],
                strategy_ledger=[],
                recall=recall,
            )
            trace = (Path(temp) / "thinking-0001.md").read_text(encoding="utf-8")

        self.assertEqual(result.strategy, "Mention the spare key.")
        self.assertEqual(len(client.payloads), 4)
        self.assertIn("RECALL", client.payloads[0]["messages"][-1]["content"])
        for request in client.payloads[1:]:
            self.assertEqual(request["id_slot"], 1)
            self.assertIn(summary, request["messages"])
            self.assertIn(latest, request["messages"])
            self.assertIn(answer_recall_block(evidence), request["messages"])
            self.assertNotIn("RECALL", repr(request["messages"]))
        self.assertIn("Under the third step.", trace)

    def test_strategy_uses_the_initial_candidates_when_it_does_not_request_recall(self) -> None:
        client = _Client(
            [
                _response(_CANDIDATES),
                _response(_COMPARISON),
                _response("Listen before answering."),
            ]
        )
        planner = _planner(client)
        checked = []
        result = planner.plan(
            system_message="Character settings.",
            messages=[_LATEST],
            strategy_ledger=[],
            recall=checked.append,
        )

        self.assertEqual(result.strategy, "Listen before answering.")
        self.assertEqual(checked, [_CANDIDATES])
        self.assertEqual(len(client.payloads), 3)
        self.assertIn("RECALL", client.payloads[0]["messages"][-1]["content"])
        self.assertNotIn("RECALL", repr(client.payloads[1]["messages"]))

    def test_strategy_fails_admission_before_dropping_recalled_evidence(self) -> None:
        client = _Client([_response('RECALL {"query":"key"}')])
        planner = _planner(client)
        planner._counter = _ContentTokenCounter()

        with self.assertRaisesRegex(ChatCliError, "planning ceiling"):
            planner.plan(
                system_message="Character settings.",
                messages=[_LATEST],
                strategy_ledger=[],
                recall=lambda _: ["required evidence " * 1500],
            )

        self.assertEqual(len(client.payloads), 1)

    def test_compacts_strategy_memory_before_projecting_final_stage(self) -> None:
        comparison = (
            "Strategy 1: Benefit: Direct; Trade-off: Abrupt\n"
            "Strategy 2: Benefit: Patient; Trade-off: Slow\n"
            "Strategy 3: Benefit: Passive; Trade-off: Stalled\nSelected strategy: 2"
        )
        oversized_strategy = "detail " * 850
        compacted = "Retain only the unanswered question."
        latest = {"role": "user", "content": "Latest turn"}
        old_history = {"role": "assistant", "content": "earlier " * 230}
        for ledger in ([oversized_strategy], [oversized_strategy, "Recent 1", "Recent 2"]):
            with self.subTest(ledger_size=len(ledger)):
                client = _Client(
                    [
                        {"choices": [{"message": {"content": text}, "finish_reason": "stop"}]}
                        for text in (
                            compacted,
                            "1. Ask.\n2. Listen.\n3. Wait.",
                            comparison,
                            "Listen before replying.",
                        )
                    ]
                )
                planner = _planner(client)
                planner._counter = _ContentTokenCounter()

                result = planner.plan(
                    system_message="Character settings.",
                    messages=[old_history, latest],
                    strategy_ledger=ledger,
                )

                self.assertEqual(result.strategy_summary, compacted)
                self.assertEqual(result.strategy_ledger, tuple(ledger[1:]))
                self.assertEqual(result.strategy, "Listen before replying.")
                self.assertEqual(len(client.payloads), 4)
                reduction, candidate = (payload["messages"] for payload in client.payloads[:2])
                self.assertIn(oversized_strategy, reduction[-1]["content"])
                self.assertNotIn(old_history, reduction)
                self.assertIn(latest, reduction)
                self.assertIn(compacted, candidate[-2]["content"])
                self.assertIn(latest, candidate)
                self.assertIn(old_history, candidate)

    def test_final_memory_compaction_reselects_history_before_candidate_request(self) -> None:
        class Counter(_TokenCounter):
            def count_completion_tokens(self, prompt: CompletionPrompt) -> int:
                super().count_completion_tokens(prompt)
                contents = [content for _, content in prompt.messages]
                if "Old turn" in contents and any("Changed memory" in text for text in contents):
                    return 1200
                return 100

        comparison = (
            "Strategy 1: Benefit: Direct; Trade-off: Abrupt\n"
            "Strategy 2: Benefit: Patient; Trade-off: Slow\n"
            "Strategy 3: Benefit: Passive; Trade-off: Stalled\nSelected strategy: 2"
        )
        client = _Client(
            [
                {"choices": [{"message": {"content": text}, "finish_reason": "stop"}]}
                for text in ("1. Ask.\n2. Listen.\n3. Wait.", comparison, "Listen before replying.")
            ]
        )
        planner = _planner(client)
        planner._counter = Counter()
        messages = [{"role": "user", "content": text} for text in ("Old turn", "Latest turn")]

        with patch.object(planner, "_bound_strategy_memory", return_value=([], "Changed memory")):
            planner.plan(
                system_message="Character settings.", messages=messages, strategy_ledger=[]
            )

        sent = client.payloads[0]["messages"]
        self.assertNotIn(messages[0], sent)
        self.assertIn(messages[1], sent)

    def test_third_segment_includes_partial_answer_only_once(self) -> None:
        client = _Client(
            [
                {"choices": [{"message": {"content": "First"}, "finish_reason": "length"}]},
                {"choices": [{"message": {"content": "Second"}, "finish_reason": "length"}]},
                {"choices": [{"message": {"content": "Third"}, "finish_reason": "stop"}]},
            ]
        )
        messages = [{"role": "user", "content": "Generate strategies"}]
        planner = _planner(client)
        counter = _TokenCounter()
        planner._counter = counter
        result = planner._call(messages, stage=ThinkingStage.CANDIDATES)

        self.assertEqual(result, "First Second Third")
        third_prompt = client.payloads[2]["messages"]
        self.assertEqual(third_prompt[:1], messages)
        self.assertEqual(len(third_prompt), 3)
        self.assertEqual(third_prompt[1], {"role": "assistant", "content": "First Second"})
        for payload in client.payloads:
            prompt = CompletionPrompt.from_request_fields(payload)
            self.assertIn(prompt, counter.prompts)
            self.assertLessEqual(len(prompt.messages) * 10 + 1 + payload["max_tokens"], 2000)

    def test_planner_context_uses_compact_contract_and_keeps_character_profile(
        self,
    ) -> None:
        system_message = """Hard behavior rules.

Output exactly:

Action: <action>

Response: <response>

Character profile:
Name: Mira"""

        planner_context = _planner(_Client([]))._planner_context(system_message)

        self.assertIn("PRIVATE ROLEPLAY PLANNING CONTEXT", planner_context)
        self.assertIn("latest user message", planner_context)
        self.assertNotIn("Hard behavior rules.", planner_context)
        self.assertNotIn("Output exactly:", planner_context)
        self.assertNotIn("Action: <action>", planner_context)
        self.assertIn("CHARACTER SETTINGS:\nName: Mira", planner_context)

    def test_candidate_task_rejects_unsupported_user_assumptions(self) -> None:
        candidates = (
            "1. Reply to the greeting.\n2. Ask a neutral question.\n3. Offer a brief update."
        )
        comparison = (
            "Strategy 1: Benefit: Grounded; Trade-off: Plain\n"
            "Strategy 2: Benefit: Neutral; Trade-off: Vague\n"
            "Strategy 3: Benefit: Brief; Trade-off: Passive\nSelected strategy: 1"
        )
        client = _Client(
            [
                {"choices": [{"message": {"content": candidates}, "finish_reason": "stop"}]},
                {"choices": [{"message": {"content": comparison}, "finish_reason": "stop"}]},
                {"choices": [{"message": {"content": "Reply briefly."}, "finish_reason": "stop"}]},
            ]
        )

        _planner(client).plan(
            system_message="Character settings.",
            messages=[{"role": "user", "content": "How are you?"}],
            strategy_ledger=[],
        )

        candidate_task = client.payloads[0]["messages"][-1]["content"]
        comparison_task = client.payloads[1]["messages"][-1]["content"]
        self.assertIn("physical presence", candidate_task)
        self.assertIn("information it explicitly provides", candidate_task)
        self.assertIn("unsupported assumptions", comparison_task)

    def test_artifact_renders_base_context_as_markdown_messages(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            planner = ThinkingPlanner(
                _Client([]),
                GenerationSettings(0.7, 0.9, 0.05, 1.1, 0.0, 0.0, 240),
                slot_id=1,
                prompt="Plan concisely.",
                max_tokens=240,
                context_max_tokens=1_000,
                keep_recent_messages=2,
                token_counter=_TokenCounter(),
                verbose=True,
                debug_dir=Path(temporary_directory),
                status=lambda _: None,
            )

            artifact = planner._artifact(
                1,
                [
                    {"role": "system", "content": "Follow the contract."},
                    {"role": "user", "content": "I need help."},
                ],
            )

            self.assertIsNotNone(artifact)
            content = artifact.read_text(encoding="utf-8")

        self.assertIn("### 1. System message\n\nFollow the contract.", content)
        self.assertIn("### 2. User message\n\nI need help.", content)
        self.assertIn("\n\n---\n\n", content)
        self.assertNotIn("[{'role':", content)

    def test_plan_preserves_context_budget_error_without_an_unchanged_retry(self) -> None:
        client = _Client([])
        planner = _planner(client, context=1)
        statuses: list[str] = []
        planner._status = statuses.append

        with self.assertRaisesRegex(ChatCliError, "cannot preserve its quality reserve"):
            planner.plan(
                system_message="Character settings.",
                messages=[{"role": "user", "content": "Help."}],
                strategy_ledger=[],
            )

        self.assertEqual(client.payloads, [])
        self.assertNotIn("Thinking> planner output was incomplete; retrying once", statuses)

    def test_comparison_validation_rejects_an_incomplete_third_strategy(self) -> None:
        comparison = """Strategy 1: Fits the character.
Strategy 2: Uses a useful scene detail.
Strategy 3: ⚠
Selected strategy: 2"""

        with self.assertRaisesRegex(ValueError, "Benefit/Trade-off"):
            _planner(_Client([]))._require_complete_comparison(comparison)

    def test_comparison_validation_accepts_all_benefits_tradeoffs_and_a_selection(self) -> None:
        comparison = """Strategy 1: Benefit: Fits the character; Trade-off: Less warmth.
Strategy 2: Benefit: Uses a scene detail; Trade-off: May distract from the user.
Strategy 3: Benefit: Brief; Trade-off: Too vague for an immediate reply.
Selected strategy: 2"""

        _planner(_Client([]))._require_complete_comparison(comparison)

    def test_comparison_validation_accepts_selected_strategy_with_label(self) -> None:
        comparison = """Strategy 1: Benefit: Fits the character; Trade-off: Less warmth.
Strategy 2: Benefit: Uses a scene detail; Trade-off: May distract from the user.
Strategy 3: Benefit: Brief; Trade-off: Too vague for an immediate reply.
Selected strategy: Strategy 2"""

        _planner(_Client([]))._require_complete_comparison(comparison)

    def test_comparison_validation_accepts_compact_lines_without_punctuation(self) -> None:
        comparison = """Strategy 1: Benefit: Immediate; Trade-off: Hasty
Strategy 2: Benefit: Keeps control; Trade-off: Delays action
Strategy 3: Benefit: Clarifies facts; Trade-off: May stall
Selected strategy: Strategy 2"""

        _planner(_Client([]))._require_complete_comparison(comparison)

    def test_comparison_validation_accepts_equivalent_compact_separators(self) -> None:
        comparison = """Strategy 1: Benefit: Immediate response. Trade-off: Less nuance
Strategy 2: Benefit: Keeps control Trade-offs: Can feel reserved
Strategy 3: Benefit: Clarifies facts; Trade-off: May stall
Selected strategy: 2"""

        _planner(_Client([]))._require_complete_comparison(comparison)

    def test_comparison_validation_accepts_unpunctuated_labels_and_detailed_lines(self) -> None:
        comparison = """Strategy 1: Benefit demonstrates character voice. Adds detail. \
Trade-off risks being vague
Strategy 2: Benefit shows dry wit Trade-off slightly longer than necessary
Strategy 3: Benefit: Brief; Trade-off: May stall
Selected strategy: 2"""

        _planner(_Client([]))._require_complete_comparison(comparison)

    def test_comparison_validation_rejects_strategy_restatements_without_tradeoffs(self) -> None:
        comparison = """Strategy 1: Mira responds with a dry tone
Strategy 2: Mira pauses and asks for clarification
Strategy 3: Mira notices the late hour
Selected strategy: 1"""

        with self.assertRaisesRegex(ValueError, "Benefit/Trade-off"):
            _planner(_Client([]))._require_complete_comparison(comparison)

    def test_comparison_validation_rejects_multiple_sentences_for_one_strategy(self) -> None:
        comparison = """Strategy 1: Fits the character. It is also relevant.
Strategy 2: Uses a useful scene detail.
Strategy 3: Is too vague for the immediate reply.
Selected strategy: 2"""

        with self.assertRaisesRegex(ValueError, "Benefit/Trade-off"):
            _planner(_Client([]))._require_complete_comparison(comparison)

    def test_plan_retries_only_an_invalid_comparison_with_feedback(self) -> None:
        candidates = """1. Ask for the address.
2. Check the timeline.
3. Call the police."""
        invalid_comparison = """Strategy 1: Acts quickly.
Strategy 2: Preserves agency.
Selected strategy: 2"""
        valid_comparison = """Strategy 1: Benefit: Acts quickly; Trade-off: May be hasty
Strategy 2: Benefit: Preserves agency; Trade-off: Requires patience
Strategy 3: Benefit: Escalates; Trade-off: May be premature
Selected strategy: 2"""
        client = _Client(
            [
                {"choices": [{"message": {"content": candidates}, "finish_reason": "stop"}]},
                {
                    "choices": [
                        {
                            "message": {"content": invalid_comparison},
                            "finish_reason": "stop",
                        }
                    ]
                },
                {
                    "choices": [
                        {
                            "message": {"content": valid_comparison},
                            "finish_reason": "stop",
                        }
                    ]
                },
                {
                    "choices": [
                        {
                            "message": {"content": "Use the timeline strategy."},
                            "finish_reason": "stop",
                        }
                    ]
                },
            ]
        )
        planner = _planner(client)
        statuses: list[str] = []
        planner._status = statuses.append

        result = planner.plan(
            system_message="Character settings.",
            messages=[{"role": "user", "content": "Help."}],
            strategy_ledger=[],
        )

        self.assertEqual(result.strategy, "Use the timeline strategy.")
        self.assertEqual(len(client.payloads), 4)
        retry_messages = client.payloads[2]["messages"]
        self.assertEqual(retry_messages[-2]["content"], invalid_comparison)
        self.assertIn("previous comparison was rejected", retry_messages[-1]["content"])
        self.assertEqual(statuses.count("Thinking> generating strategies"), 1)
        self.assertIn(
            "Thinking> comparison format was invalid; retrying comparison once",
            statuses,
        )

    def test_plan_reports_the_validation_reason_after_comparison_retry(self) -> None:
        candidates = "1. Ask for the address.\n2. Check the timeline.\n3. Call the police."
        invalid_comparison = "Strategy 1: Acts quickly.\nSelected strategy: 1"
        client = _Client(
            [
                {"choices": [{"message": {"content": candidates}, "finish_reason": "stop"}]},
                *[
                    {
                        "choices": [
                            {
                                "message": {"content": invalid_comparison},
                                "finish_reason": "stop",
                            }
                        ]
                    }
                    for _ in range(2)
                ],
            ]
        )

        with self.assertRaises(ChatCliError) as raised:
            _planner(client).plan(
                system_message="Character settings.",
                messages=[{"role": "user", "content": "Help."}],
                strategy_ledger=[],
            )

        self.assertIn("Private thinking comparison failed after retry", raised.exception.message)
        self.assertIn("Benefit/Trade-off", raised.exception.message)
        self.assertNotIn("configured budget", str(raised.exception))

    def test_candidate_validation_rejects_strategy_over_three_lines(self) -> None:
        candidates = """1. First line.
Second line.
Third line.
Fourth line.
2. Second strategy.
3. Third strategy."""

        with self.assertRaisesRegex(ValueError, "three-line limit"):
            _planner(_Client([]))._require_complete_candidates(candidates)

    def test_call_continues_a_length_limited_planning_response(self) -> None:
        client = _Client(
            [
                {
                    "choices": [
                        {
                            "message": {"content": "Strategy 3: investigate"},
                            "finish_reason": "length",
                        }
                    ]
                },
                {
                    "choices": [
                        {
                            "message": {"content": " the envelope first."},
                            "finish_reason": "stop",
                        }
                    ]
                },
            ]
        )

        result = _planner(client)._call(
            [{"role": "user", "content": "Generate strategies"}], stage=ThinkingStage.CANDIDATES
        )

        self.assertEqual(result, "Strategy 3: investigate the envelope first.")
        self.assertEqual(len(client.payloads), 2)
        continuation = client.payloads[1]["messages"]
        self.assertEqual(continuation[-2]["role"], "assistant")
        self.assertIn("Strategy 3", continuation[-2]["content"])
        self.assertIn("Continue exactly", continuation[-1]["content"])

    def test_plan_uses_stage_specific_output_targets(self) -> None:
        candidates = "1. Ask.\n2. Listen.\n3. Wait."
        comparison = (
            "Strategy 1: Benefit: Direct; Trade-off: Abrupt\n"
            "Strategy 2: Benefit: Patient; Trade-off: Slow\n"
            "Strategy 3: Benefit: Passive; Trade-off: Stalled\nSelected strategy: 2"
        )
        client = _Client(
            [
                {"choices": [{"message": {"content": candidates}, "finish_reason": "stop"}]},
                {"choices": [{"message": {"content": comparison}, "finish_reason": "stop"}]},
                {
                    "choices": [
                        {
                            "message": {"content": "Listen before replying."},
                            "finish_reason": "stop",
                        }
                    ]
                },
            ]
        )
        planner = _planner(client, override=600)

        planner.plan(
            system_message="Character settings.",
            messages=[{"role": "user", "content": "Help."}],
            strategy_ledger=[],
        )

        self.assertEqual(
            [payload["max_tokens"] for payload in client.payloads],
            [256, 256, 96],
        )

    def test_plan_discards_oldest_history_to_preserve_quality_reserve(self) -> None:
        candidates = "1. Ask.\n2. Listen.\n3. Wait."
        comparison = (
            "Strategy 1: Benefit: Direct; Trade-off: Abrupt\n"
            "Strategy 2: Benefit: Patient; Trade-off: Slow\n"
            "Strategy 3: Benefit: Passive; Trade-off: Stalled\nSelected strategy: 2"
        )
        client = _Client(
            [
                {"choices": [{"message": {"content": candidates}, "finish_reason": "stop"}]},
                {"choices": [{"message": {"content": comparison}, "finish_reason": "stop"}]},
                {
                    "choices": [
                        {"message": {"content": "Listen before replying."}, "finish_reason": "stop"}
                    ]
                },
            ]
        )
        planner = _planner(client)
        counter = _TokenCounter()
        planner._counter = counter
        messages = [{"role": "user", "content": f"old message {index}"} for index in range(60)] + [
            {"role": "user", "content": "latest message"}
        ]

        planner.plan(
            system_message="Character settings.",
            messages=messages,
            strategy_ledger=[],
        )

        candidate_messages = client.payloads[0]["messages"]
        candidate_contents = [message["content"] for message in candidate_messages]
        candidate_prompt = CompletionPrompt.from_request_fields(client.payloads[0])
        self.assertIn(candidate_prompt, counter.prompts)
        self.assertNotIn("old message 0", candidate_contents)
        self.assertIn("latest message", candidate_contents)
        self.assertLessEqual(
            planner._counter.count_message_tokens(candidate_messages, add_generation_prompt=True),
            planner._policy.prompt_ceiling(),
        )

    def test_plan_recondenses_strategy_memory_that_exceeds_its_reserve(self) -> None:
        client = _Client(
            [
                {
                    "choices": [
                        {
                            "message": {"content": "Keep only unanswered question."},
                            "finish_reason": "stop",
                        }
                    ]
                }
            ]
        )
        planner = _planner(client)
        planner._counter = _ContentTokenCounter()
        ledger = ["old guidance " + "detail " * 500]

        reduced_ledger, reduced_summary = planner._bound_strategy_memory(
            ledger, "", "Character settings.", [{"role": "user", "content": "Help."}]
        )

        self.assertEqual(reduced_ledger, [])
        self.assertEqual(reduced_summary, "Keep only unanswered question.")
        self.assertEqual(len(client.payloads), 1)

    def test_strategy_memory_reduction_trims_history_to_fit_its_own_request(self) -> None:
        candidates = "1. Ask.\n2. Listen.\n3. Wait."
        comparison = (
            "Strategy 1: Benefit: Direct; Trade-off: Abrupt\n"
            "Strategy 2: Benefit: Patient; Trade-off: Slow\n"
            "Strategy 3: Benefit: Passive; Trade-off: Stalled\nSelected strategy: 2"
        )
        client = _Client(
            [
                {
                    "choices": [
                        {"message": {"content": "Earlier guidance."}, "finish_reason": "stop"}
                    ]
                },
                {"choices": [{"message": {"content": candidates}, "finish_reason": "stop"}]},
                {"choices": [{"message": {"content": comparison}, "finish_reason": "stop"}]},
                {
                    "choices": [
                        {"message": {"content": "Listen before replying."}, "finish_reason": "stop"}
                    ]
                },
            ]
        )
        planner = _planner(client)
        planner._counter = _ContentTokenCounter()
        messages = [
            {"role": "user", "content": f"early-{index} " + "detail " * 10} for index in range(100)
        ] + [{"role": "user", "content": "latest message"}]

        planner.plan(
            system_message="Character settings.",
            messages=messages,
            strategy_ledger=["one", "two", "three"],
        )

        reduction_contents = [message["content"] for message in client.payloads[0]["messages"]]
        self.assertNotIn(messages[0]["content"], reduction_contents)
        self.assertIn("latest message", reduction_contents)

    def test_request_clamps_output_to_exact_remaining_context(self) -> None:
        client = _Client(
            [{"choices": [{"message": {"content": "Done."}, "finish_reason": "stop"}]}]
        )
        planner = _planner(client, context=200)

        planner._call(
            [{"role": "user", "content": "Generate strategies"}],
            stage=ThinkingStage.CANDIDATES,
        )

        # _TokenCounter counts this one-message prompt as 11 tokens.  The
        # candidate target is 256, so the request uses the exact 189-token
        # remainder while remaining above its 128-token minimum.
        self.assertEqual(client.payloads[0]["max_tokens"], 189)
        self.assertEqual(client.payloads[0]["chat_template_kwargs"], {"enable_thinking": False})

    def test_request_rejects_capacity_below_stage_minimum(self) -> None:
        planner = _planner(_Client([]), context=138)

        # The one-message prompt costs 11 tokens. Candidate generation requires
        # 128 output tokens, so 139 is the smallest valid context window.
        with self.assertRaisesRegex(ChatCliError, r"prompt \+ 128 required output > 138"):
            planner._call(
                [{"role": "user", "content": "Generate strategies"}],
                stage=ThinkingStage.CANDIDATES,
            )

    def test_request_rejects_configured_limit_below_stage_minimum(self) -> None:
        with self.assertRaisesRegex(ChatCliError, r"thinking-max-tokens \(64\) is too small"):
            _planner(_Client([]), override=64)._call(
                [{"role": "user", "content": "Generate strategies"}],
                stage=ThinkingStage.CANDIDATES,
            )

    def test_call_rejects_a_planning_response_that_remains_cut_off(self) -> None:
        client = _Client(
            [
                {"choices": [{"message": {"content": "unfinished"}, "finish_reason": "length"}]}
                for _ in range(MAX_THINKING_CONTINUATION_SEGMENTS)
            ]
        )

        with self.assertRaisesRegex(ChatCliError, "cut off before completion"):
            _planner(client)._call(
                [{"role": "user", "content": "Generate strategies"}], stage=ThinkingStage.CANDIDATES
            )


class ThinkingBudgetPolicyTests(unittest.TestCase):
    def test_integer_ceilings(self) -> None:
        policy = ThinkingBudgetPolicy(100, None)
        self.assertEqual(policy.prompt_ceiling(), 55)
        self.assertEqual(policy.memory_ceiling(), 15)
        self.assertEqual(policy.prompt_limit(48), 52)

    def test_stage_caps_and_initial_allowances(self) -> None:
        rows = [
            (None, 768, 288),
            (128, 128, 128),
            (256, 256, 256),
            (300, 300, 288),
            (512, 512, 288),
            (1024, 768, 288),
        ]
        for override, long_cap, short_cap in rows:
            with self.subTest(override=override):
                policy = ThinkingBudgetPolicy(2000, override)
                for stage in ThinkingStage:
                    short = stage == ThinkingStage.CONDENSATION
                    cap = short_cap if short else long_cap
                    self.assertEqual(policy.attempt_cap(stage), cap)
                    self.assertEqual(
                        policy.request_allowance(stage, cap), min(96 if short else 256, cap)
                    )


def _response(content: Any, reason: str = "stop", **extra: Any) -> dict[str, Any]:
    return {"choices": [{"message": {"content": content}, "finish_reason": reason}], **extra}


_CANDIDATES = "1. Ask.\n2. Listen.\n3. Wait."
_COMPARISON = (
    "Strategy 1: Benefit: Direct; Trade-off: Abrupt\n"
    "Strategy 2: Benefit: Patient; Trade-off: Slow\n"
    "Strategy 3: Benefit: Passive; Trade-off: Stalled\nSelected strategy: 2"
)
_LATEST = {"role": "user", "content": "Latest turn"}


class ThinkingAttemptTests(unittest.TestCase):
    def test_exact_grants_with_success_or_cutoff_on_final_segment(self) -> None:
        rows = [
            (None, [256, 256, 256], [96, 96, 96]),
            (128, [128], [96, 32]),
            (256, [256], [96, 96, 64]),
            (300, [256, 44], [96, 96, 96]),
            (512, [256, 256], [96, 96, 96]),
            (1024, [256, 256, 256], [96, 96, 96]),
            (257, [256, 1], [96, 96, 65]),
        ]
        for override, long_grants, short_grants in rows:
            for stage in ThinkingStage:
                short = stage == ThinkingStage.CONDENSATION
                grants = short_grants if short else long_grants
                for reason in ("stop", "length"):
                    with self.subTest(override=override, stage=stage, reason=reason):
                        client = _Client(
                            [_response("partial", "length")] * (len(grants) - 1)
                            + [_response("final" if reason == "stop" else "", reason)]
                        )
                        planner = _planner(client, override=override)
                        if reason == "stop":
                            self.assertTrue(planner._call([_LATEST], stage=stage).endswith("final"))
                        else:
                            conditions = "cumulative allowance exhausted"
                            if len(grants) == 3:
                                conditions += ", segment limit exhausted"
                            with self.assertRaisesRegex(ChatCliError, conditions):
                                planner._call([_LATEST], stage=stage)
                        self.assertEqual([p["max_tokens"] for p in client.payloads], grants)
                        self.assertEqual([p["id_slot"] for p in client.payloads], [1] * len(grants))

    def test_context_clamp_charges_the_full_grant(self) -> None:
        class Counter(_TokenCounter):
            def count_completion_tokens(self, prompt: CompletionPrompt) -> int:
                return 150

        for override, context, expected in [(300, 350, [200, 100]), (None, 300, [150] * 3)]:
            with self.subTest(override=override):
                client = _Client(
                    [_response("partial", "length", usage={"completion_tokens": 1})] * len(expected)
                )
                planner = _planner(client, context=context, override=override)
                planner._counter = Counter()
                reason = "cumulative allowance exhausted" if override else "segment limit exhausted"
                with self.assertRaisesRegex(ChatCliError, reason) as caught:
                    planner._call([_LATEST], stage=ThinkingStage.CANDIDATES)
                self.assertIn(f"remaining={0 if override else 318}", str(caught.exception))
                self.assertEqual([p["max_tokens"] for p in client.payloads], expected)

    def test_stop_with_exact_initial_minimum_for_direct_condensation(self) -> None:
        client = _Client([_response("Done")])
        self.assertEqual(
            _planner(client, override=48)._call([_LATEST], stage=ThinkingStage.CONDENSATION),
            "Done",
        )
        self.assertEqual([p["max_tokens"] for p in client.payloads], [48])

    def test_invalid_envelope_and_unconfirmed_stop_never_repair(self) -> None:
        for response in (
            {},
            {"choices": []},
            {"choices": [None]},
            {"choices": [{"message": {"content": "x"}}]},
            _response("x", None),
            _response("x", "tool_calls"),
            _response(7),
            _response(None),
        ):
            with self.subTest(response=response):
                client = _Client([response])
                with self.assertRaisesRegex(ChatCliError, "candidate generation segment 1"):
                    _planner(client).plan(
                        system_message="Character", messages=[_LATEST], strategy_ledger=[]
                    )
                self.assertEqual(len(client.payloads), 1)

    def test_token_count_and_completion_transport_failures_bypass_format_repair(self) -> None:
        for failure in ("token counting failed", "completion transport failed"):
            with self.subTest(failure=failure):
                client = _Client([_response(_CANDIDATES)])
                planner = _planner(client)
                error = ChatCliError(failure)
                if failure == "token counting failed":
                    target, method = planner._counter, "count_completion_tokens"
                else:
                    target, method = client, "post_json"
                with (
                    patch.object(target, method, side_effect=error) as failed_call,
                    self.assertRaises(ChatCliError) as caught,
                ):
                    planner.plan(system_message="Character", messages=[_LATEST], strategy_ledger=[])
                self.assertIs(caught.exception, error)
                failed_call.assert_called_once()
                self.assertEqual(client.payloads, [])

    def test_blank_comparison_repair_includes_feedback_without_rejected_text(self) -> None:
        client = _Client(
            [_response(_CANDIDATES), _response(" "), _response(_COMPARISON), _response("Wait")]
        )
        _planner(client).plan(system_message="Character", messages=[_LATEST], strategy_ledger=[])
        original, repair = (p["messages"] for p in client.payloads[1:3])
        self.assertEqual(repair[:-1], original)
        self.assertEqual(repair[-1]["role"], "user")
        self.assertIn("rejected because: planner returned empty response", repair[-1]["content"])

    def test_empty_cutoff_cannot_trigger_format_repair(self) -> None:
        for override, reason in ((None, "no progress"), (128, "allowance exhausted")):
            with self.subTest(override=override):
                client = _Client([_response(" ", "length")])
                with self.assertRaisesRegex(ChatCliError, reason):
                    _planner(client, override=override).plan(
                        system_message="Character",
                        messages=[_LATEST],
                        strategy_ledger=[],
                    )
                self.assertEqual(len(client.payloads), 1)

    def test_preserves_newline_on_either_side_of_boundary(self) -> None:
        for split in (7, 8):
            with self.subTest(split=split):
                client = _Client(
                    [_response(_CANDIDATES[:split], "length"), _response(_CANDIDATES[split:])]
                )
                result = _planner(client)._call([_LATEST], stage=ThinkingStage.CANDIDATES)
                self.assertEqual(result, _CANDIDATES)
                self.assertEqual(client.payloads[1]["messages"][-2]["content"], _CANDIDATES[:split])

    def test_candidate_repair_after_continuation_shares_repair_with_comparison(self) -> None:
        client = _Client(
            [
                _response("invalid", "length"),
                _response("partial ending"),
                _response(_CANDIDATES),
                _response("invalid comparison"),
            ]
        )
        planner = _planner(client, override=300)
        with self.assertRaisesRegex(
            ChatCliError, "comparison failed after retry.*Benefit/Trade-off"
        ):
            planner.plan(system_message="Character", messages=[_LATEST], strategy_ledger=[])
        self.assertEqual([p["max_tokens"] for p in client.payloads], [256, 44, 256, 256])
        first, continuation, repaired, comparison = (p["messages"] for p in client.payloads)
        self.assertEqual(continuation[:-2], first)
        self.assertEqual(repaired, first)
        self.assertEqual(comparison[:-2], first)

    def test_blank_final_segment_retries_only_condensation_without_feedback(self) -> None:
        client = _Client(
            [
                _response(_CANDIDATES),
                _response(_COMPARISON),
                _response("unfinished", "length"),
                _response(" "),
                _response("Wait before responding."),
            ]
        )
        result = _planner(client).plan(
            system_message="Character", messages=[_LATEST], strategy_ledger=[]
        )
        self.assertEqual(result.strategy, "Wait before responding.")
        self.assertEqual([p["max_tokens"] for p in client.payloads], [256, 256, 96, 96, 96])
        self.assertEqual(client.payloads[2], client.payloads[4])


class ThinkingPromptFitTests(unittest.TestCase):
    def test_exact_quality_ceiling_and_one_above(self) -> None:
        # A continuation needs one token, so the quality ceiling binds in a 100-token slot.
        for count in (55, 56):
            with self.subTest(count=count):
                client = _Client([_response("partial", "length"), _response("done")])
                planner = _planner(client, context=100, override=90)

                class SegmentCounter(_TokenCounter):
                    continuation_count: int

                    def count_completion_tokens(self, prompt: CompletionPrompt) -> int:
                        return self.continuation_count if len(prompt.messages) > 1 else 50

                counter = SegmentCounter()
                counter.continuation_count = count
                planner._counter = counter
                if count == 55:
                    self.assertEqual(
                        planner._call([_LATEST], stage=ThinkingStage.CONDENSATION), "partial done"
                    )
                    self.assertEqual([p["max_tokens"] for p in client.payloads], [50, 40])
                else:
                    with self.assertRaisesRegex(ChatCliError, "56 prompt tokens > 55"):
                        planner._call([_LATEST], stage=ThinkingStage.CONDENSATION)
                    self.assertEqual(len(client.payloads), 1)

    def test_projection_accepts_equality_and_rejects_one_token_more(self) -> None:
        for count in (38, 39):
            with self.subTest(count=count):

                class Counter(_TokenCounter):
                    prompt_count: int

                    def count_completion_tokens(self, prompt: CompletionPrompt) -> int:
                        return self.prompt_count

                client = _Client([])
                planner = _planner(client, context=1000)
                counter = Counter()
                counter.prompt_count = count
                planner._counter = counter
                if count == 38:
                    self.assertEqual(planner._project_history([], [], [_LATEST], []), [])
                else:
                    with self.assertRaisesRegex(ChatCliError, "551 projected tokens.*550-token"):
                        planner._project_history([], [], [_LATEST], [])

    def test_exponential_search_measures_at_most_sixteen_suffixes(self) -> None:
        planner = _planner(_Client([]))
        counter = _TokenCounter()
        planner._counter = counter
        history = [{"role": "user", "content": str(i)} for i in range(64)]
        dropped, prompt, count = planner._fit_prompt([], history, [_LATEST], 101)
        self.assertEqual(dropped, 55)
        self.assertEqual(count, 101)
        self.assertIn(prompt, counter.prompts)
        self.assertLessEqual(len(counter.prompts), 16)
        self.assertEqual(len(counter.prompts), len(set(counter.prompts)))

    def test_nonmonotonic_counts_return_a_verified_fit_or_measured_required_prompt(self) -> None:
        class Counter(_TokenCounter):
            counts: dict[int, int]

            def count_completion_tokens(self, prompt: CompletionPrompt) -> int:
                self.prompts.append(prompt)
                return self.counts[len(prompt.messages) - 1]

        counter = Counter()
        planner = _planner(_Client([]))
        planner._counter = counter
        history = [{"role": "user", "content": str(i)} for i in range(6)]
        counter.counts = {6: 10, 5: 10, 4: 10, 3: 1, 2: 2, 1: 10, 0: 12}
        self.assertEqual(planner._fit_prompt([], history, [_LATEST], 5)[::2], (3, 1))
        counter.counts[2] = 10
        self.assertEqual(planner._fit_prompt([], history, [_LATEST], 5)[::2], (3, 1))
        counter.counts[3] = 10
        counter.prompts.clear()
        self.assertEqual(planner._fit_prompt([], history, [_LATEST], 5)[::2], (6, 12))
        self.assertEqual(len(counter.prompts), len(history) + 1)
        self.assertEqual(len(counter.prompts), len(set(counter.prompts)))
        counter.prompts.clear()
        self.assertEqual(planner._fit_prompt([], [], [_LATEST], 5)[::2], (0, 12))
        self.assertEqual(len(counter.prompts), 1)

    def test_only_optional_history_shrinks_on_repair_and_continuation(self) -> None:
        old = {"role": "user", "content": "Old turn"}
        summary = {"role": "system", "content": "CONVERSATION MEMORY:\nVisible summary"}
        rejected = "Rejected comparison"
        partial = "Strategy 1: Benefit: Direct; Trade-off: Abrupt\n"
        counter = _TokenCounter()

        class Counter(_TokenCounter):
            def count_completion_tokens(self, prompt: CompletionPrompt) -> int:
                counter.prompts.append(prompt)
                contents = [content for _, content in prompt.messages]
                if old["content"] in contents and rejected in contents:
                    return 1101
                return 100

        class Client(_Client):
            def post_json(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
                prompt = CompletionPrompt.from_request_fields(payload)
                if counter.prompts[-1] != prompt or prompt.enable_thinking is not False:
                    raise AssertionError("final admission did not measure the submitted prompt")
                if 100 + payload["max_tokens"] > 2000:
                    raise AssertionError("request exceeds the slot")
                return super().post_json(path, payload)

        client = Client(
            [
                _response(_CANDIDATES),
                _response(rejected),
                _response(partial, "length"),
                _response(_COMPARISON[len(partial) :]),
                _response("Wait"),
            ]
        )
        planner = _planner(client)
        planner._counter = Counter()
        transcript = [summary, old, _LATEST]
        result = planner.plan(system_message="Character", messages=transcript, strategy_ledger=[])
        self.assertEqual(result.strategy, "Wait")
        self.assertEqual(transcript, [summary, old, _LATEST])
        self.assertEqual([p["max_tokens"] for p in client.payloads], [256, 256, 256, 256, 96])
        for index, payload in enumerate(client.payloads):
            messages = payload["messages"]
            contents = [msg["content"] for msg in messages]
            self.assertEqual(messages.count(summary), 1)
            self.assertEqual(messages.count(_LATEST), 1)
            self.assertEqual(messages.count(old), int(index in (0, 1, 4)))
            self.assertEqual(contents.count(rejected), int(index in (2, 3)))
            self.assertEqual(
                sum("previous comparison was rejected" in t for t in contents), int(index in (2, 3))
            )
            self.assertEqual(contents.count(partial), int(index == 3))

    def test_comparison_continuation_shrinks_history_until_the_stage_finishes(self) -> None:
        old = {"role": "user", "content": "Old turn"}
        first_segment, second_segment, third_segment = _COMPARISON.split("\n", 2)

        class Counter(_TokenCounter):
            def count_completion_tokens(self, prompt: CompletionPrompt) -> int:
                contents = [content for _, content in prompt.messages]
                if old["content"] in contents and first_segment + "\n" in contents:
                    return 1101
                return 100

        client = _Client(
            [
                _response(_CANDIDATES),
                _response(first_segment + "\n", "length"),
                _response(second_segment + "\n", "length"),
                _response(third_segment),
                _response("Wait"),
            ]
        )
        planner = _planner(client)
        planner._counter = Counter()

        result = planner.plan(
            system_message="Character", messages=[old, _LATEST], strategy_ledger=[]
        )

        self.assertEqual(result.strategy, "Wait")
        self.assertEqual([p["max_tokens"] for p in client.payloads], [256, 256, 256, 256, 96])
        for index, payload in enumerate(client.payloads):
            self.assertEqual(payload["messages"].count(old), int(index in (0, 1, 4)))
            self.assertEqual(payload["messages"].count(_LATEST), 1)
        self.assertEqual(
            client.payloads[3]["messages"][-2]["content"],
            first_segment + "\n" + second_segment + "\n",
        )

    def test_comparison_continuation_rejects_required_tail_without_posting(self) -> None:
        summary = {"role": "system", "content": "CONVERSATION MEMORY:\nVisible summary"}

        class Counter(_TokenCounter):
            def count_completion_tokens(self, prompt: CompletionPrompt) -> int:
                if ("assistant", "Large partial answer") in prompt.messages:
                    return 1101
                return 100

        client = _Client([_response(_CANDIDATES), _response("Large partial answer", "length")])
        planner = _planner(client)
        planner._counter = Counter()
        with tempfile.TemporaryDirectory() as directory:
            planner._verbose = True
            planner._debug_dir = Path(directory)
            with self.assertRaisesRegex(
                ChatCliError, "comparison segment 2.*required prompt.*1101"
            ) as caught:
                planner.plan(
                    system_message="Character", messages=[summary, _LATEST], strategy_ledger=[]
                )
            artifact = caught.exception.log_path
            self.assertIsNotNone(artifact)
            diagnostics = artifact.read_text(encoding="utf-8")
            self.assertIn("## Projected base context", diagnostics)
            self.assertIn("projected_final=612", diagnostics)
            self.assertIn(
                "comparison segment 2/3: cap=768, remaining=512, prompt=1101", diagnostics
            )
            self.assertIn(
                "effective_output=0, context=2000, kept_optional=0/0, admitted=False", diagnostics
            )
        self.assertEqual(len(client.payloads), 2)
        for payload in client.payloads:
            self.assertEqual(payload["messages"].count(summary), 1)
            self.assertEqual(payload["messages"].count(_LATEST), 1)


class ThinkingMemoryTests(unittest.TestCase):
    def test_foreground_and_background_share_preparation_and_fresh_memory_allowances(self) -> None:
        ledger = ["older guidance", "recent one", "recent two"]
        summary = "previous " * 330
        oversized = "unresolved " * 330
        system = "visible contract " * 2000 + "\n\nCharacter profile:\nName: Alice"
        memory_responses = [
            _response("older", "length"),
            _response(oversized),
            _response("compressed", "length"),
            _response("memory"),
        ]
        foreground = _Client(
            memory_responses
            + [
                _response(_CANDIDATES),
                _response(_COMPARISON),
                _response("Wait"),
            ]
        )
        background = _Client(memory_responses.copy())
        foreground_planner = _planner(foreground, override=300)
        background_planner = _planner(background, override=300)
        for planner in (foreground_planner, background_planner):
            planner._counter = _ContentTokenCounter()
        args = {
            "system_message": system,
            "messages": [_LATEST],
            "strategy_ledger": ledger,
            "strategy_summary": summary,
        }

        plan = foreground_planner.plan(**args)
        memory = background_planner.compact_memory(**args)

        self.assertEqual(plan.strategy_summary, memory.strategy_summary)
        self.assertEqual(plan.strategy_ledger, memory.strategy_ledger)
        self.assertEqual(memory.strategy_summary, "compressed memory")
        self.assertEqual(memory.strategy_ledger, ())
        self.assertEqual(ledger, ["older guidance", "recent one", "recent two"])
        self.assertEqual(foreground.payloads[:4], background.payloads)
        self.assertEqual([p["max_tokens"] for p in background.payloads], [256, 44, 256, 44])
        first_task = background.payloads[0]["messages"][-1]["content"]
        self.assertIn(summary, first_task)
        self.assertIn(ledger[0], first_task)
        self.assertNotIn(ledger[1], first_task)
        second_task = background.payloads[2]["messages"][-1]["content"]
        self.assertIn(oversized.strip(), second_task)
        self.assertTrue(all(entry in second_task for entry in ledger[1:]))
        self.assertNotIn("visible contract", str(foreground.payloads))
        self.assertIn("Name: Alice", str(foreground.payloads))

    def test_rendered_memory_boundary_and_failed_recount(self) -> None:
        class Counter(_TokenCounter):
            def count_completion_tokens(self, prompt: CompletionPrompt) -> int:
                return 24

            factor = 1

            def count_message_tokens(self, messages, *, add_generation_prompt):
                if add_generation_prompt or len(messages) != 1 or messages[0]["role"] != "system":
                    raise AssertionError("count the complete rendered memory as one system message")
                content = messages[0]["content"]
                if "RECENT CONDENSED STRATEGIES:" not in content:
                    raise AssertionError("expected rendered memory labels")
                return self.factor * (15 if "fits" in content else 16)

        for summary, result in (
            ("", ""),
            ("fits", "fits"),
            ("oversized", "fits"),
            ("oversized", "still oversized"),
        ):
            with self.subTest(summary=summary, result=result):
                client = _Client([_response(result)] if summary == "oversized" else [])
                counter = Counter()
                # Allow the larger slot to meet the 128-token compression minimum.
                context = 200 if summary == "oversized" else 100
                counter.factor = context // 100
                planner = _planner(client, context=context)
                planner._counter = counter
                args = {
                    "system_message": "Character",
                    "messages": [_LATEST],
                    "strategy_ledger": [],
                    "strategy_summary": summary,
                }
                if result == "still oversized":
                    with self.assertRaisesRegex(ChatCliError, "32 tokens > 30-token"):
                        planner.compact_memory(**args)
                else:
                    self.assertEqual(planner.compact_memory(**args).strategy_summary, result)
                self.assertEqual(len(client.payloads), int(summary == "oversized"))

    def test_strategy_memory_can_drop_latest_message_while_foreground_protects_it(self) -> None:
        class Counter(_TokenCounter):
            def count_completion_tokens(self, prompt: CompletionPrompt) -> int:
                return 1101 if ("user", _LATEST["content"]) in prompt.messages else 100

        client = _Client([_response("Summary"), _response("Summary")])
        planner = _planner(client)
        planner._counter = Counter()
        args = {
            "system_message": "Character",
            "messages": [_LATEST],
            "strategy_ledger": ["older", "recent 1", "recent 2"],
        }

        self.assertEqual(planner.compact_memory(**args).strategy_summary, "Summary")
        with self.assertRaisesRegex(ChatCliError, "projected tokens with required context"):
            planner.plan(**args)
        self.assertEqual(len(client.payloads), 2)
        for payload in client.payloads:
            self.assertNotIn(_LATEST, payload["messages"])

    def test_unavailable_artifact_directory_does_not_override_memory_result(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            blocked = Path(directory) / "not-a-directory"
            blocked.touch()
            for reason in ("stop", "unsupported"):
                with self.subTest(reason=reason):
                    client = _Client([_response("Summary", reason)])
                    planner = _planner(client)
                    planner._verbose = True
                    planner._debug_dir = blocked
                    args = {
                        "system_message": "Character",
                        "messages": [_LATEST],
                        "strategy_ledger": ["older", "recent 1", "recent 2"],
                    }
                    if reason == "stop":
                        self.assertEqual(planner.compact_memory(**args).strategy_summary, "Summary")
                    else:
                        with self.assertRaisesRegex(ChatCliError, "unconfirmed finish_reason"):
                            planner.compact_memory(**args)
                    self.assertEqual(len(client.payloads), 1)

    def test_blank_completed_memory_fails_in_both_paths_without_retry(self) -> None:
        for operation in ("plan", "compact_memory"):
            with self.subTest(operation=operation):
                client = _Client([_response(" ")])
                with self.assertRaisesRegex(ChatCliError, "strategy-memory reduction.*empty"):
                    getattr(_planner(client), operation)(
                        system_message="Character",
                        messages=[_LATEST],
                        strategy_ledger=["older", "recent 1", "recent 2"],
                    )
                self.assertEqual(len(client.payloads), 1)
