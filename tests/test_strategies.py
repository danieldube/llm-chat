"""Regression coverage for reviewing and saving strategies across turns."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

from llm_chat.assets import GenerationSettings, RoleplayAssets
from llm_chat.chat import ChatSession
from llm_chat.completion import CompletionCapacity
from llm_chat.errors import ChatCliError
from llm_chat.history import ChatHistoryRepository
from llm_chat.strategies import StrategyPair, StrategyState
from llm_chat.thinking import StrategyReview, ThinkingPlanner


def _completion(content: str) -> dict[str, object]:
    return {"choices": [{"finish_reason": "stop", "message": {"content": content}}]}


def _review(long_term: str, short_term: str, guidance: str = "Answer the question.") -> str:
    return json.dumps({"long_term": long_term, "short_term": short_term, "guidance": guidance})


class StrategyReviewTests(unittest.TestCase):
    def setUp(self) -> None:
        self.client = Mock()
        self.counter = Mock()
        self.counter.count_completion_tokens.return_value = 120
        self.planner = ThinkingPlanner(
            self.client,
            GenerationSettings(0.7, 0.9, 0.05, 1.1, 0.0, 0.0, 64),
            slot_id=1,
            prompt="Plan concisely.",
            max_tokens=None,
            context_max_tokens=4096,
            keep_recent_messages=2,
            token_counter=self.counter,
            verbose=False,
            debug_dir=None,
            status=lambda _: None,
        )

    def test_one_request_can_keep_a_goal_and_change_the_step(self) -> None:
        prior = StrategyPair("Find the key", "Ask about the drawer")
        self.client.post_json.return_value = _completion(_review("keep", "Check the desk"))

        plan = self.planner.review(
            system_message="Name: Guide",
            messages=[{"role": "user", "content": "The drawer is empty."}],
            active=prior,
        )

        self.assertEqual(plan.strategies, StrategyPair("Find the key", "Check the desk"))
        self.assertIn("Find the key", plan.guidance)
        self.assertIn("Check the desk", plan.guidance)
        self.client.post_json.assert_called_once()

    def test_single_json_code_fence_does_not_require_a_repair(self) -> None:
        review = _review("Find the key", "Ask about the drawer")
        self.client.post_json.return_value = _completion(f"```json\n{review}\n```")
        plan = self.planner.review(
            system_message="Name: Guide",
            messages=[{"role": "user", "content": "The key is still missing."}],
            active=StrategyPair(),
        )
        self.assertEqual(plan.strategies, StrategyPair("Find the key", "Ask about the drawer"))
        self.client.post_json.assert_called_once()

    def test_goal_replacement_requires_a_fresh_step_decision(self) -> None:
        self.client.post_json.side_effect = [
            _completion(_review("Find the map", "keep")),
            _completion(_review("Find the map", "clear")),
        ]
        plan = self.planner.review(
            system_message="Name: Guide",
            messages=[{"role": "user", "content": "We have the key."}],
            active=StrategyPair("Find the key", "Open the drawer"),
        )
        self.assertEqual(plan.strategies, StrategyPair("Find the map"))
        self.assertEqual(self.client.post_json.call_count, 2)

    def test_recall_reuses_the_review_with_evidence(self) -> None:
        self.client.post_json.side_effect = [
            _completion('RECALL {"query":"key"}'),
            _completion(_review("keep", "clear")),
        ]
        recall = Mock(side_effect=[["The key is in the box."]])
        self.planner.review(
            system_message="Name: Guide",
            messages=[{"role": "user", "content": "Where did we put the key?"}],
            active=StrategyPair("Find the key"),
            recall=recall,
        )
        recall.assert_called_once()
        self.assertEqual(self.client.post_json.call_count, 2)
        final_messages = self.client.post_json.call_args.args[1]["messages"]
        self.assertIn("The key is in the box.", str(final_messages))
        self.assertNotIn("RECALL", str(final_messages))


class StrategyPersistenceTests(unittest.TestCase):
    def test_older_saves_start_empty_and_round_trip_both_snapshots(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            repository = ChatHistoryRepository(Path(directory))
            chat_id = repository.create_chat("Guide")
            self.assertEqual(
                repository.load_chat_state("Guide", chat_id).strategies, StrategyState()
            )

            strategies = StrategyState(
                active=StrategyPair("Find the key", "Check the desk"),
                previous=StrategyPair("Find the key", "Ask about the drawer"),
            )
            repository.save_chat("Guide", chat_id, [], strategies=strategies)

            self.assertEqual(repository.load_chat_state("Guide", chat_id).strategies, strategies)


class StrategyTurnTests(unittest.TestCase):  # pylint: disable=too-many-public-methods
    def setUp(self) -> None:
        # pylint: disable-next=consider-using-with
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.repository = ChatHistoryRepository(Path(directory))
        self.chat_id = self.repository.create_chat("Guide")
        self.before = StrategyPair("Find the key", "Ask about the drawer")
        self.after = StrategyPair("Find the key", "Check the desk")
        self.planner = Mock()
        self.planner.review.return_value = StrategyReview(self.after, "Check the desk if relevant.")

    def _session(self, state: StrategyState, messages=None) -> ChatSession:
        return ChatSession(
            RoleplayAssets("Speak directly.", "Name: Guide"),
            GenerationSettings(0.7, 0.9, 0.05, 1.1, 0.0, 0.0, 128),
            Mock(),
            history_repo=self.repository,
            chat_id=self.chat_id,
            initial_messages=messages,
            token_counter=Mock(
                count_completion_tokens=Mock(return_value=120),
                count_message_tokens=Mock(return_value=20),
            ),
            context_max_tokens=4096,
            thinking_planner=self.planner,
            initial_strategies=state,
            review_strategies=True,
        )

    def test_commits_a_guided_reply_and_regenerates_from_the_saved_checkpoint(self) -> None:
        reply = "Action: I turn to the desk.\nResponse: I'll look here."
        with patch.object(ChatSession, "_stream_reply", return_value=(reply, "stop")) as stream:
            session = self._session(StrategyState(self.before))
            with (
                patch("builtins.input", side_effect=["The drawer is empty.", "/quit"]),
                redirect_stdout(io.StringIO()),
            ):
                session.run()

            self.assertIn("Check the desk", str(stream.call_args.args[0]))
            saved = self.repository.load_chat_state("Guide", self.chat_id)
            self.assertEqual(saved.strategies, StrategyState(self.after, self.before))
            self.assertEqual(saved.strategy_ledger, [])

            revised = StrategyPair("Find the key", "Ask what else is nearby")
            self.planner.review.return_value = StrategyReview(revised, "Ask gently.")
            session = self._session(saved.strategies, saved.messages)
            with (
                patch("builtins.input", side_effect=["/", "/quit"]),
                redirect_stdout(io.StringIO()),
            ):
                session.run()

        self.assertEqual(self.planner.review.call_args.kwargs["active"], self.before)
        saved = self.repository.load_chat_state("Guide", self.chat_id)
        self.assertEqual(saved.strategies, StrategyState(revised, self.before))
        self.assertEqual(len(saved.messages), 2)

    def test_direct_fallback_keeps_the_committed_pair(self) -> None:
        session = self._session(StrategyState(self.before))
        with (
            patch.object(
                ChatSession,
                "_stream_reply",
                side_effect=[
                    ("Malformed guided reply", "stop"),
                    ("Malformed repair", "stop"),
                    ("The direct reply", "stop"),
                ],
            ) as stream,
            patch("builtins.input", side_effect=["The drawer is empty.", "/quit"]),
            redirect_stdout(io.StringIO()),
        ):
            session.run()

        self.assertEqual(stream.call_count, 3)
        self.assertNotIn("Check the desk", str(stream.call_args.args[0]))
        saved = self.repository.load_chat_state("Guide", self.chat_id)
        self.assertEqual(saved.strategies, StrategyState(self.before, self.before))
        self.assertEqual(saved.messages[-1]["content"], "The direct reply")

    def test_guidance_that_would_consume_reply_room_is_skipped(self) -> None:
        session = self._session(StrategyState(self.before))
        with (
            patch.object(
                ChatSession, "_completion_capacity", return_value=CompletionCapacity(4060, 36, 0)
            ),
            patch.object(
                ChatSession, "_stream_reply", return_value=("A direct reply", "stop")
            ) as stream,
            patch("builtins.input", side_effect=["The drawer is empty.", "/quit"]),
            redirect_stdout(io.StringIO()),
        ):
            session.run()

        stream.assert_called_once()
        self.assertNotIn("Check the desk", str(stream.call_args.args[0]))
        state = self.repository.load_chat_state("Guide", self.chat_id)
        self.assertEqual(state.strategies, StrategyState(self.before, self.before))

    def test_failed_regeneration_restores_the_original_pair_and_reply(self) -> None:
        state = StrategyState(self.after, self.before)
        messages = [
            {"role": "user", "content": "The drawer is empty."},
            {"role": "assistant", "content": "I'll check the desk."},
        ]
        session = self._session(state, messages)
        error = ChatCliError("Server returned no answer")
        with (
            patch.object(ChatSession, "_request_reply", side_effect=error),
            self.assertRaisesRegex(ChatCliError, "Server returned no answer"),
        ):
            session._regenerate_last_reply()  # pylint: disable=protected-access

        session._persist_history()  # pylint: disable=protected-access
        saved = self.repository.load_chat_state("Guide", self.chat_id)
        self.assertEqual(saved.strategies, state)
        self.assertEqual(saved.messages, messages)

    def test_reset_clears_the_pair_and_checkpoint(self) -> None:
        session = self._session(StrategyState(self.after, self.before))
        with (
            patch("builtins.input", side_effect=["/reset", "/quit"]),
            redirect_stdout(io.StringIO()),
        ):
            session.run()

        self.assertEqual(
            self.repository.load_chat_state("Guide", self.chat_id).strategies, StrategyState()
        )
