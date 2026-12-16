"""Tests that private strategy planning never accepts truncated responses."""

# These are deliberately white-box planner transaction tests: private state and
# validation helpers are exercised directly without widening the production API.
# pylint: disable=protected-access,too-few-public-methods,too-many-locals
# pylint: disable=too-many-public-methods,no-self-use

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

from llm_chat.assets import GenerationSettings
from llm_chat.errors import ChatCliError
from llm_chat.thinking import MAX_THINKING_CONTINUATION_SEGMENTS, ThinkingPlanner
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


def _planner(client: _Client) -> ThinkingPlanner:
    return ThinkingPlanner(
        client,
        GenerationSettings(0.7, 0.9, 0.05, 1.1, 0.0, 0.0, 240),
        slot_id=1,
        prompt="Plan concisely.",
        max_tokens=240,
        context_max_tokens=2_000,
        keep_recent_messages=2,
        token_counter=_TokenCounter(),
        verbose=False,
        debug_dir=None,
        status=lambda _: None,
    )


class ThinkingPlannerCompletionTests(unittest.TestCase):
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
        result = planner._call(messages, 240)

        self.assertEqual(result, "First Second Third")
        third_prompt = client.payloads[2]["messages"]
        self.assertEqual(third_prompt[:1], messages)
        self.assertEqual(len(third_prompt), 3)
        self.assertEqual(third_prompt[1], {"role": "assistant", "content": "First Second"})
        self.assertEqual(
            counter.prompts,
            [CompletionPrompt.from_request_fields(payload) for payload in client.payloads],
        )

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
        planner = _planner(client)
        planner._context_max_tokens = 1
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

        result = _planner(client)._call([{"role": "user", "content": "Generate strategies"}], 240)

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
        planner = _planner(client)
        planner._max_tokens = 600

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
        first_stage_index = counter.prompts.index(candidate_prompt)
        projection = counter.prompts[first_stage_index - 1]
        self.assertEqual(
            projection.messages[: len(candidate_prompt.messages)], candidate_prompt.messages
        )
        self.assertNotIn("old message 0", candidate_contents)
        self.assertIn("latest message", candidate_contents)
        self.assertLessEqual(
            planner._counter.count_message_tokens(candidate_messages, add_generation_prompt=True),
            int(planner._context_max_tokens * 0.55),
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
        planner = _planner(client)
        planner._context_max_tokens = 200

        planner._call(
            [{"role": "user", "content": "Generate strategies"}],
            240,
            stage="candidate generation",
        )

        # _TokenCounter counts this one-message prompt as 11 tokens.  The
        # candidate target is 256, so the request uses the exact 189-token
        # remainder while remaining above its 128-token minimum.
        self.assertEqual(client.payloads[0]["max_tokens"], 189)
        self.assertEqual(client.payloads[0]["chat_template_kwargs"], {"enable_thinking": False})

    def test_request_rejects_capacity_below_stage_minimum(self) -> None:
        planner = _planner(_Client([]))
        planner._context_max_tokens = 138

        # The one-message prompt costs 11 tokens. Candidate generation requires
        # 128 output tokens, so 139 is the smallest valid context window.
        with self.assertRaisesRegex(ChatCliError, r"prompt \+ 128 required output > 138"):
            planner._call(
                [{"role": "user", "content": "Generate strategies"}],
                240,
                stage="candidate generation",
            )

    def test_request_rejects_configured_limit_below_stage_minimum(self) -> None:
        with self.assertRaisesRegex(ChatCliError, r"thinking-max-tokens \(64\) is too small"):
            _planner(_Client([]))._call(
                [{"role": "user", "content": "Generate strategies"}],
                64,
                stage="candidate generation",
            )

    def test_call_rejects_a_planning_response_that_remains_cut_off(self) -> None:
        client = _Client(
            [
                {"choices": [{"message": {"content": "unfinished"}, "finish_reason": "length"}]}
                for _ in range(MAX_THINKING_CONTINUATION_SEGMENTS)
            ]
        )

        with self.assertRaisesRegex(ChatCliError, "cut off before completion"):
            _planner(client)._call([{"role": "user", "content": "Generate strategies"}], 240)
