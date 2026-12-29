"""Regression coverage for recall transport, selection, and archive recovery."""

# White-box workflows keep prompt, persistence, and report assertions together.
# pylint: disable=protected-access,too-complex,too-many-locals,too-many-statements
# pylint: disable=too-many-nested-blocks,too-many-public-methods

from __future__ import annotations

import io
import json
import unittest
from contextlib import ExitStack, nullcontext, redirect_stderr, redirect_stdout
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from llm_chat.assets import GenerationSettings, RoleplayAssets
from llm_chat.chat import ChatSession
from llm_chat.completion import CompletionCapacity
from llm_chat.errors import ChatCliError
from llm_chat.history import ChatHistoryRepository, ChatState
from llm_chat.recall import (
    ArchivedTurn,
    CommandGate,
    RecallArchive,
    RecallExcerpt,
    RecallSelection,
    RecallState,
    parse_selection,
)
from llm_chat.thinking import ThinkingPlanner, ThinkingResult
from llm_chat.token_counter import CompletionPrompt
from llm_chat.workflows import ChatModeWorkflow


class _Counter:
    def count_completion_tokens(self, prompt: CompletionPrompt) -> int:
        return sum(self.count_text_tokens(text) for _, text in prompt.messages)

    @staticmethod
    def count_text_tokens(text: str) -> int:
        return len(text) // 4 + 1

    def count_message_tokens(self, messages, *, add_generation_prompt: bool) -> int:
        return sum(self.count_text_tokens(message["content"]) for message in messages) + int(
            add_generation_prompt
        )


class _Client:  # pylint: disable=too-few-public-methods
    def __init__(self, chunks: list[list[str]], finish_reasons: list[str] | None = None) -> None:
        self.chunks = iter(chunks)
        self.finish_reasons = iter(finish_reasons or ["stop"] * len(chunks))
        self.requests = []
        self.last_stream_finish_reason: str | None = None

    def post_json_stream(self, _path, payload):
        self.requests.append(payload)
        self.last_stream_finish_reason = next(self.finish_reasons)
        return iter(next(self.chunks))


class RecallProtocolTests(unittest.TestCase):
    def setUp(self) -> None:
        # unittest owns the context so the fixture survives until cleanup.
        self.debug_log = (
            Path(
                self.enterContext(TemporaryDirectory())  # pylint: disable=consider-using-with
            )
            / "chat-debug.log"
        )

    def _summary_files(self) -> list[Path]:
        return sorted(self.debug_log.parent.glob("recall-*.md"))

    @staticmethod
    def _session(client, **options) -> ChatSession:
        return ChatSession(
            RoleplayAssets("Speak directly.", "Name: Guide"),
            GenerationSettings(0.2, 0.9, 0.1, 1.1, 0.0, 0.0, 128),
            client,
            initial_messages=[{"role": "user", "content": "Where did we put the key?"}],
            token_counter=_Counter(),
            context_max_tokens=4096,
            slot_id=2,
            **options,
        )

    def test_recalled_text_does_not_emit_raw_template_delimiters(self) -> None:
        text = "History mentions <start_of_turn> and [INST]."
        excerpt = RecallExcerpt(1, text).message()
        quoted = excerpt["content"].partition(": ")[2]

        self.assertNotIn("<start_of_turn>", quoted)
        self.assertNotIn("[INST]", quoted)
        self.assertEqual(json.loads(quoted), text)

    def test_lancedb_archive_reopens_replaces_and_resets_turns(self) -> None:
        vector = Mock()
        vector.tolist.return_value = [1.0, 0.0]
        encoder = Mock()
        encoder.passage_embed.side_effect = lambda passages: [vector] * len(passages)
        encoder.query_embed.side_effect = lambda _: [vector]
        path = self.debug_log.parent / "archive"
        state = RecallState()
        state.record("Where is the key?", "On the desk.")

        archive = RecallArchive()
        with patch("fastembed.TextEmbedding", return_value=encoder):
            archive.prepare_model()
        archive.flush(path, state)
        state.pending.clear()

        reopened = RecallArchive()
        with patch("fastembed.TextEmbedding", return_value=encoder):
            reopened.prepare_model()
        (original,) = reopened.search(path, state, "key", set())
        self.assertEqual(original.position, 1)
        self.assertIn("On the desk.", original.text)

        state.record("Where is the key?", "Under the stairs.", regenerate=True)
        self.assertEqual(reopened.search(path, state, "key", set()), [])
        reopened.flush(path, state)
        state.pending.clear()
        (replacement,) = reopened.search(path, state, "key", set())
        self.assertEqual(replacement.position, 1)
        self.assertIn("Under the stairs.", replacement.text)

        state.reset()
        reopened.flush(path, state)
        self.assertEqual(reopened.search(path, state, "key", set()), [])

    def test_switching_back_reads_replaced_archive_turn(self) -> None:
        vector = Mock()
        vector.tolist.return_value = [1.0, 0.0]
        encoder = Mock()
        encoder.passage_embed.side_effect = lambda passages: [vector] * len(passages)
        encoder.query_embed.side_effect = lambda _: [vector]
        reader, writer = RecallArchive(), RecallArchive()
        for archive in (reader, writer):
            with patch("fastembed.TextEmbedding", return_value=encoder):
                archive.prepare_model()

        repo = ChatHistoryRepository(self.debug_log.parent / "chats")
        chat_id = repo.create_chat("Guide")
        path = repo.recall_path("Guide", chat_id)
        state = RecallState()
        state.record("Where is the key?", "On the desk.")
        initial_lock = repo.acquire_chat_lock("Guide", chat_id)
        session = self._session(
            _Client([]),
            history_repo=repo,
            chat_id=chat_id,
            chat_lock=initial_lock,
            recall_archive=reader,
            initial_recall=state,
        )
        self.addCleanup(session._release_chat_lock)
        session._persist_history()
        (original,) = reader.search(path, state, "key", set())
        self.assertIn("On the desk.", original.text)

        with redirect_stdout(io.StringIO()):
            session._start_new_chat()
            with ExitStack() as writer_lock:
                writer_lock.callback(repo.acquire_chat_lock("Guide", chat_id).release)
                updated = repo.load_chat_state("Guide", chat_id).recall
                updated.record("Where is the key?", "Under the stairs.", regenerate=True)
                writer.flush(path, updated)
                updated.pending.clear()
                repo.save_chat("Guide", chat_id, [], recall=updated)
            session._switch_chat(chat_id)

        (replacement,) = session._find_recalls("key", set(), set())
        self.assertIn("Under the stairs.", replacement.text)

    def test_fragmented_commands_and_unselected_excerpts_stay_out_of_reply(self) -> None:
        client = _Client(
            [
                ["RE", 'CALL {"query":"key"}', "\n\nAction: discarded prose"],
                ['{"keep":[1],"query":"staircase location"}'],
                ['{"keep":[]}'],
                ["Under the third stair."],
            ],
            ["length", "stop", "stop", "stop"],
        )
        archive = Mock(spec=RecallArchive)
        archive.search.side_effect = [
            [
                RecallExcerpt(1, "The key is under the third stair.\nUnder the loose board."),
                RecallExcerpt(2, "Soup."),
            ],
            [RecallExcerpt(3, "The stairs lead to the attic.")],
        ]
        repo = ChatHistoryRepository(self.debug_log.parent / "chats")
        session = self._session(
            client,
            history_repo=repo,
            chat_id="1",
            recall_archive=archive,
            initial_recall=RecallState(position=3),
            verbose=True,
            debug_log_path=self.debug_log,
        )

        with redirect_stdout(io.StringIO()) as output, redirect_stderr(io.StringIO()) as summary:
            self.assertEqual(session._request_reply(), "Under the third stair.")

        first, selection, refinement, final = (request["messages"] for request in client.requests)
        recall_prompt = first[0]["content"]
        self.assertEqual(first[0]["role"], "system")
        self.assertIn("CLI recall command", recall_prompt)
        self.assertFalse(any("CLI recall command" in msg["content"] for msg in first[1:]))
        for index, messages in enumerate((first, selection, refinement, final), 1):
            context = self.debug_log.with_name(f"context-window-{index:04d}.md")
            count = self.debug_log.with_name(f"count-tokens-{index:04d}.md")
            for snapshot in (context, count):
                body = snapshot.read_text(encoding="utf-8")
                for message in messages:
                    self.assertIn(message["content"], body)
        first_snapshot = self.debug_log.with_name("context-window-0001.md")
        self.assertIn("Request: Recall offer", first_snapshot.read_text(encoding="utf-8"))
        stable_prefix = first[:-1]
        self.assertIn("search before guessing", first[-1]["content"])
        self.assertIn('RECALL {"query":"<search phrase>"}', first[-1]["content"])
        self.assertEqual(selection[: len(stable_prefix)], stable_prefix)
        self.assertEqual(refinement[: len(stable_prefix)], stable_prefix)
        self.assertEqual(final[1 : len(stable_prefix)], stable_prefix[1:])
        self.assertNotIn("CLI recall command", final[0]["content"])
        self.assertIn("Candidate recall from turn 1", selection[len(stable_prefix)]["content"])
        self.assertIn("Kept recall from turn 1", final[len(stable_prefix)]["content"])
        self.assertNotIn("Soup", repr(final))
        self.assertNotIn("attic", repr(final))
        self.assertNotIn('RECALL {"query":"key"}', repr(selection))
        self.assertEqual({request["id_slot"] for request in client.requests}, {2})
        self.assertEqual(output.getvalue(), "Guide> Under the third stair.\n")
        self.assertEqual(summary.getvalue(), "")
        (summary_file,) = self._summary_files()
        self.assertEqual(summary_file.relative_to(self.debug_log.parent), Path("recall-4.md"))
        log_summary = summary_file.read_text(encoding="utf-8")
        self.assertNotIn("Recall summary", self.debug_log.read_text(encoding="utf-8"))
        commands, results = log_summary.split("## Recalled turns")
        self.assertIn("Recall instruction: Sent", commands)
        results, used = results.split("## Used in answer context")
        self.assertIn('RECALL {"query":"key"}', commands)
        self.assertIn('{"keep":[1],"query":"staircase location"}', commands)
        self.assertIn('{"keep":[]}', commands)
        self.assertIn(
            "**Turn 1**\n\n    The key is under the third stair.\n    Under the loose board.",
            results,
        )
        self.assertIn("**Turn 2**\n\n    Soup.", results)
        self.assertIn("**Turn 3**\n\n    The stairs lead to the attic.", results)
        self.assertIn("**Turn 1**", used)
        self.assertNotIn("discarded prose", log_summary)
        self.assertNotIn("Soup", used)
        self.assertNotIn("attic", used)

    def test_follow_up_can_withdraw_a_kept_excerpt_without_new_candidates(self) -> None:
        client = _Client(
            [
                ['RECALL {"query":"key"}'],
                ['{"keep":[1],"query":"map"}'],
                ['{"keep":[],"drop":[1]}'],
                ["I remember the map."],
            ]
        )
        archive = Mock(spec=RecallArchive)
        archive.search.side_effect = [[RecallExcerpt(1, "Discarded memory.")], []]
        session = self._session(
            client,
            history_repo=ChatHistoryRepository(self.debug_log.parent / "chats"),
            chat_id="1",
            recall_archive=archive,
            initial_recall=RecallState(position=3),
            verbose=True,
            debug_log_path=self.debug_log,
        )
        session._messages[:0] = [
            {"role": "user", "content": "Do you have the map?"},
            {"role": "assistant", "content": "I left the map in the study."},
        ]

        with redirect_stdout(io.StringIO()):
            self.assertEqual(session._request_reply(), "I remember the map.")

        self.assertEqual(
            archive.search.call_args_list[0].kwargs["retained"],
            {("Do you have the map?", "I left the map in the study.")},
        )
        self.assertIn("Kept recall from turn 1", repr(client.requests[2]["messages"]))
        self.assertIn("There are no new candidates", repr(client.requests[2]["messages"]))
        self.assertNotIn("Discarded memory.", repr(client.requests[3]["messages"]))
        (summary_file,) = self._summary_files()
        report = summary_file.read_text(encoding="utf-8")
        self.assertIn("## Withdrawn recalls\n\n- Turn 1", report)
        self.assertNotIn("Discarded memory.", report.split("## Used in answer context")[1])

    def test_archive_excludes_complete_retained_pairs_before_ranking(self) -> None:
        encoder_factory = Mock()
        encoder_factory.return_value.query_embed.return_value = [Mock()]
        with patch(
            "llm_chat.recall.import_module",
            return_value=SimpleNamespace(TextEmbedding=encoder_factory),
        ):
            archive = RecallArchive()
            archive.prepare_model()
        table = Mock()
        table.search.return_value.where.return_value.to_list.return_value = [
            {"position": 1, "user": "Same question", "reply": "Same reply"},
            {"position": 2, "user": "Same question", "reply": "Different reply"},
            {"position": 3, "user": "Unrelated question", "reply": "Another reply"},
        ]
        candidate = RecallExcerpt(2, "Different reply")

        with (
            patch.object(archive, "_open", return_value=table),
            patch.object(archive, "_rank", return_value=[(1.0, candidate)]) as rank,
        ):
            self.assertEqual(
                archive.search(
                    Path("unused"),
                    RecallState(),
                    "question",
                    {3},
                    retained={("Same question", "Same reply")},
                ),
                [candidate],
            )
        self.assertEqual([row["position"] for row in rank.call_args.args[0]], [2])

    def test_final_answer_uses_one_block_without_the_search_instruction(self) -> None:
        client = _Client(
            [['RECALL {"query":"key"}'], ['{"keep":[1,2]}'], ["Under the third stair."]]
        )
        archive = Mock(spec=RecallArchive)
        archive.search.return_value = [
            RecallExcerpt(1, "The key is under the third stair."),
            RecallExcerpt(2, "The staircase is inside the lighthouse."),
        ]
        session = self._session(
            client,
            history_repo=ChatHistoryRepository(self.debug_log.parent / "chats"),
            chat_id="1",
            recall_archive=archive,
            initial_recall=RecallState(position=2),
            verbose=True,
            debug_log_path=self.debug_log,
        )
        with redirect_stdout(io.StringIO()) as output:
            self.assertEqual(session._request_reply(), "Under the third stair.")

        first, selection, answer = (request["messages"] for request in client.requests)
        for messages in (first, selection):
            self.assertIn("CLI recall command", messages[0]["content"])
        self.assertEqual(len(answer), len(first))
        self.assertEqual(answer[1:-1], first[1:-1])
        self.assertEqual(answer[-1]["role"], "system")
        self.assertTrue(answer[-1]["content"].startswith("Recalled turns for this answer."))
        self.assertIn(
            'Kept recall from turn 1: "The key is under the third stair."', answer[-1]["content"]
        )
        self.assertIn("Kept recall from turn 2", answer[-1]["content"])
        self.assertNotIn("CLI recall command", repr(answer))
        self.assertNotIn("RECALL", repr(answer))
        snapshot = self.debug_log.with_name("context-window-0003.md").read_text(encoding="utf-8")
        self.assertIn(answer[-1]["content"], snapshot)
        self.assertNotIn("RECALL", snapshot)
        self.assertEqual(output.getvalue(), "Guide> Under the third stair.\n")

    def test_answer_prompt_explains_how_to_apply_recalled_corrections(self) -> None:
        client = _Client(
            [['RECALL {"query":"exhibit code"}'], ['{"keep":[3],"drop":[]}'], ["VIOLET-29"]]
        )
        archive = Mock(spec=RecallArchive)
        archive.search.return_value = [
            RecallExcerpt(3, "The current code is VIOLET-29. It replaces SILVER-18."),
        ]
        session = self._session(
            client,
            history_repo=ChatHistoryRepository(self.debug_log.parent / "chats"),
            chat_id="1",
            recall_archive=archive,
            initial_recall=RecallState(position=3),
        )
        with redirect_stdout(io.StringIO()):
            session._request_reply()

        evidence = client.requests[-1]["messages"][-1]["content"]
        self.assertIn("Higher turn IDs are more recent", evidence)
        self.assertIn("prefer an explicit correction over the value it supersedes", evidence)
        self.assertIn('Kept recall from turn 3: "The current code is VIOLET-29.', evidence)

    def test_commands_in_answers_after_recall_stay_out_of_completed_turns(self) -> None:
        command = 'RECALL {"query":"key"}'
        for answer, retry, continuation, expected in (
            (command, "Under the third stair.", None, "Under the third stair."),
            (command, command, None, "Hello."),
            (command, "Under the third", [" stair."], "Under the third stair."),
            (command, "Under the third", ["RE", command[2:]], "Hello."),
            ("Under the third", None, [" stair."], "Under the third stair."),
            ("Under the third", None, ["RE", command[2:]], "Hello."),
        ):
            with (
                self.subTest(answer=answer, retry=retry, continuation=continuation),
                TemporaryDirectory() as root,
            ):
                replies = [[command], ['{"keep":[1]}'], [answer]]
                if retry is not None:
                    replies.append([retry])
                finish_reasons = ["stop"] * len(replies)
                if continuation is not None:
                    finish_reasons[-1] = "length"
                    finish_reasons.append("stop")
                    replies.append(continuation)
                inputs = ["Where is the key?"]
                rejected = expected == "Hello."
                if rejected:
                    replies.append(["Hello."])
                    finish_reasons.append("stop")
                    inputs.append("Hello")
                repo = ChatHistoryRepository(Path(root))
                chat_id = repo.create_chat("Guide")
                archive = Mock(spec=RecallArchive)
                archive.search.return_value = [RecallExcerpt(1, "The key is under the stair.")]
                archived: list[ArchivedTurn] = []
                archive.flush.side_effect = lambda _, state, turns=archived: turns.extend(
                    state.pending
                )
                client = _Client(replies, finish_reasons)
                session = self._session(
                    client,
                    history_repo=repo,
                    chat_id=chat_id,
                    recall_archive=archive,
                    initial_recall=RecallState(position=1),
                    thinking_planner=None,
                )
                with (
                    patch.object(session._status_bar, "read_input", side_effect=[*inputs, "/exit"]),
                    redirect_stdout(io.StringIO()) as output,
                    redirect_stderr(io.StringIO()) as warnings,
                ):
                    session.run()

                archive.search.assert_called_once()
                self.assertEqual(len(client.requests), len(replies))
                if retry is not None:
                    ordinary = repr(client.requests[3]["messages"])
                    self.assertNotIn("CLI recall command", ordinary)
                    self.assertNotIn("Recalled turns for this answer", ordinary)
                self.assertNotIn(command, output.getvalue())
                state = repo.load_chat_state("Guide", chat_id)
                self.assertEqual(state.messages[-2]["content"], inputs[-1])
                self.assertEqual(state.messages[-1]["content"], expected)
                self.assertEqual(len(state.messages), 3)
                self.assertEqual(archived, [ArchivedTurn(2, inputs[-1], expected)])
                self.assertEqual("Turn rejected." in warnings.getvalue(), rejected)

    def test_strategy_requests_recall_before_the_final_reply(self) -> None:
        for plan_ok in (True, False):
            with self.subTest(plan_ok=plan_ok):
                reply = (
                    "Action: Points to the stairs.\nResponse: Under the third step."
                    if plan_ok
                    else "Under the third step."
                )
                client = _Client([['{"keep":[1]}'], [reply]])
                planner = Mock(spec=ThinkingPlanner)
                archive = Mock(spec=RecallArchive)
                archive.search.return_value = [RecallExcerpt(1, "The key is under the third step.")]
                session = self._session(
                    client,
                    thinking_planner=planner,
                    history_repo=ChatHistoryRepository(self.debug_log.parent / "chats"),
                    chat_id="1",
                    recall_archive=archive,
                    initial_recall=RecallState(position=1),
                )

                def plan(*, succeeds=plan_ok, **kwargs):
                    evidence = kwargs["recall"]('RECALL {"query":"key"}')
                    self.assertEqual(
                        evidence, ['Kept recall from turn 1: "The key is under the third step."']
                    )
                    if not succeeds:
                        raise ChatCliError("Planning exceeded its budget")
                    return ThinkingResult("Point out the third step.")

                planner.plan.side_effect = plan
                with redirect_stdout(io.StringIO()):
                    self.assertEqual(session._request_reply(), reply)

                planner.plan.assert_called_once()
                self.assertEqual(len(client.requests), 2)
                self.assertIn(
                    "The key is under the third step.",
                    client.requests[-1]["messages"][-1]["content"],
                )
                self.assertNotIn("RECALL", repr(client.requests[-1]))
                if plan_ok:
                    self.assertIn(
                        "PRIVATE RESPONSE GUIDANCE: Point out the third step.",
                        repr(client.requests[-1]),
                    )
                else:
                    self.assertNotIn("PRIVATE RESPONSE GUIDANCE", repr(client.requests[-1]))

    def test_successful_strategy_with_no_search_skips_the_visible_recall_offer(self) -> None:
        reply = "Action: Nods.\nResponse: We can talk later."
        client = _Client([[reply]])
        planner = Mock(spec=ThinkingPlanner)
        archive = Mock(spec=RecallArchive)
        session = self._session(
            client,
            thinking_planner=planner,
            recall_archive=archive,
            initial_recall=RecallState(position=1),
        )

        def plan(**kwargs):
            self.assertIsNone(kwargs["recall"]("1. Listen.\n2. Ask.\n3. Wait."))
            return ThinkingResult("Listen.")

        planner.plan.side_effect = plan
        with redirect_stdout(io.StringIO()):
            self.assertEqual(session._request_reply(), reply)

        self.assertEqual(len(client.requests), 1)
        self.assertNotIn("RECALL", repr(client.requests[0]))
        archive.search.assert_not_called()

    def test_narrow_selection_budget_falls_back_to_answer(self) -> None:
        client = _Client([['RECALL {"query":"key"}'], ["I don't remember."]])
        archive = Mock(spec=RecallArchive)
        archive.search.return_value = [RecallExcerpt(1, "historical context " * 400)]
        session = self._session(
            client,
            history_repo=Mock(spec=ChatHistoryRepository),
            chat_id="1",
            recall_archive=archive,
            initial_recall=RecallState(position=1),
        )
        session._context_max_tokens = 450
        with redirect_stdout(io.StringIO()):
            self.assertEqual(session._request_reply(), "I don't remember.")
        self.assertEqual(len(client.requests), 2)
        self.assertNotIn("historical context", repr(client.requests[-1]))

    def test_template_rejection_during_recall_admission_uses_ordinary_reply(self) -> None:
        counter = _Counter()
        for rejected, reject_on, selection_replies in (
            ("Candidate recall from turn", 1, []),
            ("Recalled turns for this answer.", 1, [['{"keep":[1]}']]),
            ("Recalled turns for this answer.", 2, [['{"keep":[1]}']]),
        ):
            with self.subTest(rejected=rejected, reject_on=reject_on):
                client = _Client(
                    [['RECALL {"query":"key"}'], *selection_replies, ["I don't remember."]]
                )
                archive = Mock(spec=RecallArchive)
                archive.search.return_value = [RecallExcerpt(1, "The key is under the stairs.")]
                session = self._session(
                    client,
                    history_repo=Mock(spec=ChatHistoryRepository),
                    chat_id="1",
                    recall_archive=archive,
                    initial_recall=RecallState(position=1),
                )
                matching_renders = Mock()

                def render(
                    prompt: CompletionPrompt,
                    marker=rejected,
                    renders=matching_renders,
                    attempt=reject_on,
                ) -> int:
                    if any(text.startswith(marker) for _, text in prompt.messages):
                        renders()
                        if renders.call_count == attempt:
                            raise ChatCliError("The chat template rejected the recall prompt")
                    return counter.count_completion_tokens(prompt)

                with (
                    patch.object(
                        session._token_counter, "count_completion_tokens", side_effect=render
                    ),
                    redirect_stdout(io.StringIO()) as output,
                ):
                    self.assertEqual(session._request_reply(), "I don't remember.")

                self.assertEqual(output.getvalue(), "Guide> I don't remember.\n")
                self.assertEqual(len(client.requests), 2 + len(selection_replies))
                self.assertEqual(matching_renders.call_count, reject_on)
                ordinary = _Client([["I don't remember."]])
                with redirect_stdout(io.StringIO()):
                    self._session(ordinary)._request_reply()
                self.assertEqual(client.requests[-1]["messages"], ordinary.requests[0]["messages"])

    def test_ordinary_reply_streams_in_one_request_with_recall_enabled(self) -> None:
        client = _Client([["The spare", " key is missing."]])
        archive = Mock(spec=RecallArchive)
        session = self._session(
            client,
            history_repo=Mock(spec=ChatHistoryRepository),
            chat_id="1",
            recall_archive=archive,
            initial_recall=RecallState(position=1),
            debug_log_path=self.debug_log,
        )
        with redirect_stdout(io.StringIO()) as output, redirect_stderr(io.StringIO()) as summary:
            self.assertEqual(session._request_reply(), "The spare key is missing.")
        self.assertEqual(output.getvalue(), "Guide> The spare key is missing.\n")
        self.assertEqual(summary.getvalue(), "")
        self.assertEqual(len(client.requests), 1)
        self.assertEqual(self._summary_files(), [])
        archive.search.assert_not_called()

    def test_verbose_summaries_use_turn_ids_for_replies_and_regeneration(self) -> None:
        self.debug_log = self.debug_log.parent / "custom" / "debug.log"
        repo = ChatHistoryRepository(self.debug_log.parent / "chats")
        archive = Mock(spec=RecallArchive)
        state = RecallState()
        session = self._session(
            _Client([["No search needed."], ["Still no search."], ["Regenerated."]]),
            verbose=True,
            debug_log_path=self.debug_log,
            history_repo=repo,
            chat_id="2",
            recall_archive=archive,
            initial_recall=state,
        )
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()) as terminal:
            reply = session._request_reply()
            state.record("Question", reply)
            (first_file,) = self._summary_files()
            original = first_file.read_text(encoding="utf-8")
            reply = session._request_reply()
            state.record("Question", reply)
            session._messages.append({"role": "assistant", "content": reply})
            session._regenerate_last_reply()

        self.assertEqual(terminal.getvalue(), "")
        self.assertEqual(
            [path.relative_to(self.debug_log.parent) for path in self._summary_files()],
            [Path("recall-1.md"), Path("recall-2.md")],
        )
        self.assertEqual(first_file.read_text(encoding="utf-8"), original)
        for index, path in enumerate(self._summary_files(), 1):
            self.assertEqual(
                path.read_text(encoding="utf-8"),
                f"# Recall summary for turn {index}\n\n"
                "- Character: Guide\n- Saved chat: 2\n- Archive generation: 0\n"
                "- Recall instruction: Not sent (there are no indexed earlier turns)\n\n"
                "## Model commands\n\nNone.\n\n## Recalled turns\n\nNone.\n\n"
                "## Used in answer context\n\n### Answer prompt 1\n\nNone.\n",
            )
        self.assertNotIn("Recall summary", self.debug_log.read_text(encoding="utf-8"))

    def test_verbose_summary_shows_when_continuation_drops_recall(self) -> None:
        client = _Client(
            [['RECALL {"query":"key"}'], ['{"keep":[1,2]}'], ["Under"], ["the stairs."]],
            ["stop", "stop", "length", "stop"],
        )
        archive = Mock(spec=RecallArchive)
        archive.search.return_value = [
            RecallExcerpt(1, "The key is under the stairs."),
            RecallExcerpt(2, "The steps were wet."),
        ]
        session = self._session(
            client,
            history_repo=ChatHistoryRepository(self.debug_log.parent / "chats"),
            chat_id="1",
            recall_archive=archive,
            initial_recall=RecallState(position=2),
            verbose=True,
            debug_log_path=self.debug_log,
        )
        original_capacity = session._completion_capacity

        def capacity(payload):
            messages = payload["messages"]
            if messages[-1]["content"].startswith("Continue from") and any(
                "Kept recall from turn 2" in message["content"] for message in messages
            ):
                return CompletionCapacity(4096, 0, 1)
            return original_capacity(payload)

        with (
            patch.object(session, "_completion_capacity", side_effect=capacity),
            redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(session._request_reply(), "Under the stairs.")

        (summary_file,) = self._summary_files()
        used = summary_file.read_text(encoding="utf-8").split("## Used in answer context")[1]
        first, continuation = used.split("### Answer prompt 2")
        self.assertIn("**Turn 1**", first)
        self.assertIn("**Turn 2**", first)
        self.assertIn("**Turn 1**", continuation)
        self.assertNotIn("**Turn 2**", continuation)
        self.assertEqual(
            sum(
                message["content"].startswith("Recalled turns for this answer.")
                for message in client.requests[-1]["messages"]
            ),
            1,
        )

    def test_archive_uses_only_the_encoder_prepared_at_startup(self) -> None:
        encoder_factory = Mock()
        encoder_factory.return_value.passage_embed.return_value = []
        archive = RecallArchive()
        turn = ArchivedTurn(1, "Question", "Answer")
        with self.assertRaisesRegex(ChatCliError, "was not prepared at startup"):
            archive._document(turn, 0)
        encoder_factory.assert_not_called()

        with patch(
            "llm_chat.recall.import_module",
            return_value=SimpleNamespace(TextEmbedding=encoder_factory),
        ):
            archive.prepare_model()
        archive._document(turn, 0)
        archive._document(turn, 0)
        encoder_factory.assert_called_once()

    def test_unavailable_encoder_leaves_turns_queued_without_retrying(self) -> None:
        runtime = import_module("onnxruntime.capi.onnxruntime_pybind11_state")
        encoder_factory = Mock(side_effect=runtime.InvalidProtobuf("Corrupt cached ONNX file"))
        archive = RecallArchive()
        context = Mock()
        context.step_timing.step.return_value = nullcontext()
        with (
            patch(
                "llm_chat.recall.import_module",
                return_value=SimpleNamespace(TextEmbedding=encoder_factory),
            ),
            patch("llm_chat.workflows.RecallArchive", return_value=archive),
            redirect_stderr(io.StringIO()) as warnings,
        ):
            self.assertIs(ChatModeWorkflow._prepare_recall_archive(context), archive)
        self.assertIn("Recall unavailable for this session", warnings.getvalue())
        self.assertIn("Corrupt cached ONNX file", warnings.getvalue())
        self.assertFalse(archive.model_ready)
        state = RecallState()
        state.record("Question", "Answer")
        repo = Mock(spec=ChatHistoryRepository)
        client = _Client([["Ordinary reply."]])
        session = self._session(
            client, history_repo=repo, chat_id="1", recall_archive=archive, initial_recall=state
        )
        with redirect_stdout(io.StringIO()):
            self.assertEqual(session._request_reply(), "Ordinary reply.")
        session._persist_history()

        self.assertEqual(len(client.requests), 1)
        encoder_factory.assert_called_once()
        repo.recall_path.assert_not_called()
        self.assertEqual(
            repo.save_chat.call_args.kwargs["recall"].pending,
            [ArchivedTurn(1, "Question", "Answer")],
        )

    def test_command_gate_opens_on_prose(self) -> None:
        gate = CommandGate()
        self.assertEqual(gate.feed("RE"), "")
        self.assertEqual(gate.feed("turn here"), "REturn here")
        self.assertEqual(gate.feed(" again"), " again")
        self.assertEqual(gate.finish(), "")

    def test_keep_ids_must_belong_to_current_candidates(self) -> None:
        self.assertIsNone(parse_selection('{"keep":[1,4]}', {1, 2}))
        self.assertIsNone(parse_selection('{"keep":[true]}', {1}))
        self.assertIsNone(parse_selection('{"keep":[],"drop":[1]}', {1}))
        self.assertEqual(
            parse_selection('{"keep":[2,1,2],"drop":[3],"query":"key"}', {1, 2}, {3}),
            RecallSelection([2, 1], [3], "key"),
        )

    def test_pending_archive_write_survives_failure_and_restart(self) -> None:
        with TemporaryDirectory() as temp:
            repo = ChatHistoryRepository(Path(temp))
            state = RecallState()
            state.record("Question", "Original")
            state.record("Question", "Replacement", regenerate=True)
            archive = Mock(spec=RecallArchive)
            archive.flush.side_effect = OSError("Temporary failure")
            session = self._session(
                _Client([]),
                history_repo=repo,
                chat_id="1",
                recall_archive=archive,
                initial_recall=state,
            )
            with redirect_stderr(io.StringIO()):
                session._persist_history()

            pending = repo.load_chat_state("Guide", "1").recall
            self.assertIsNotNone(pending)
            self.assertEqual(
                [(turn.position, turn.reply) for turn in pending.pending], [(1, "Replacement")]
            )

            archive.flush.side_effect = None
            reopened = self._session(
                _Client([]),
                history_repo=repo,
                chat_id="1",
                recall_archive=archive,
                initial_recall=pending,
            )
            reopened._persist_history()
            self.assertEqual(repo.load_chat_state("Guide", "1").recall.pending, [])
            with patch.object(archive, "flush", side_effect=OSError("Temporary failure")):
                pending.reset()
                with redirect_stderr(io.StringIO()):
                    reopened._persist_history()
                reset = repo.load_chat_state("Guide", "1").recall
                self.assertEqual((reset.generation, reset.position, reset.cleanup), (1, 0, True))

    def test_failed_index_checkpoint_preserves_backfill_from_reduced_transcript(self) -> None:
        messages = [
            {"role": "user", "content": "Question"},
            {"role": "assistant", "content": "Answer"},
        ]
        repo = ChatHistoryRepository(self.debug_log.parent / "chats")
        archive = Mock(spec=RecallArchive)
        session = self._session(
            _Client([]),
            history_repo=repo,
            chat_id="1",
            recall_archive=archive,
            saved_state=ChatState(
                [], "Summary", archived_messages=messages, summary_source_end_id=2
            ),
        )
        save_chat = repo.save_chat

        def fail_checkpoint(*args, **kwargs):
            if not kwargs["recall"].pending:
                raise ChatCliError("Checkpoint could not be saved")
            save_chat(*args, **kwargs)

        with (
            patch.object(repo, "save_chat", side_effect=fail_checkpoint),
            redirect_stderr(io.StringIO()),
        ):
            session._persist_history()

        saved = repo.load_chat_state("Guide", "1")
        self.assertEqual(saved.archived_messages, messages)
        self.assertEqual(saved.messages, [])
        self.assertEqual(saved.conversation_summary, "Summary")
        self.assertEqual(saved.recall.pending, [ArchivedTurn(1, "Question", "Answer")])
        self.assertEqual(session._chat_state().recall.pending, saved.recall.pending)

        session._persist_history()
        self.assertEqual(repo.load_chat_state("Guide", "1").recall.pending, [])
        self.assertEqual(archive.flush.call_count, 2)
