"""Tests for workflow-level configuration decisions."""

from __future__ import annotations

import io
import unittest
from contextlib import redirect_stderr
from types import SimpleNamespace
from unittest.mock import Mock, patch

from llm_chat.assets import GenerationSettings, RoleplayAssets
from llm_chat.cli import parse_args
from llm_chat.history import ChatState
from llm_chat.recall import RecallState
from llm_chat.timing import StepTimingLogger
from llm_chat.workflows import ChatModeWorkflow, WorkflowContext, WorkflowDependencies


class ThinkingContextBudgetTests(unittest.TestCase):
    def test_thinking_uses_the_server_slot_budget_without_a_separate_option(self) -> None:
        self.assertFalse(hasattr(parse_args([]), "thinking_context_max_tokens"))


class DefaultRecallTests(unittest.TestCase):
    def setUp(self) -> None:
        self.repo = Mock()
        self.session = Mock()
        runtime = SimpleNamespace(
            client=Mock(),
            context_max_tokens=4096,
            per_slot_ctx_size=4096,
            slot_id=0,
            token_counter=Mock(),
            slot_reservation=None,
            thinking_slot_reservation=None,
        )
        self.workflow = ChatModeWorkflow(
            WorkflowDependencies(
                Mock(return_value=runtime), self.session, Mock(return_value=self.repo), Mock()
            )
        )
        self.context = WorkflowContext(
            parse_args(["--disable-thinking", "--chat-id", "1"]),
            GenerationSettings(0.2, 0.9, 0.1, 1.1, 0.0, 0.0, 128),
            False,
            StepTimingLogger(Mock(), False),
            Mock(),
            Mock(),
            None,
        )
        self.assets = RoleplayAssets("Speak directly.", "Name: Guide")

    def test_interactive_chat_prepares_recall_before_running_the_session(self) -> None:
        self.repo.load_chat_state.return_value = ChatState([], "")
        with (
            patch("llm_chat.workflows.RecallArchive") as archive,
            patch.object(self.workflow, "_run_chat_session") as run_session,
        ):
            archive.return_value.prepare_model.side_effect = self.session.assert_not_called
            run_session.side_effect = lambda *_: (
                archive.return_value.prepare_model.assert_called_once()
            )
            self.assertEqual(self.workflow.run(self.assets, self.context), 0)

        archive.assert_called_once_with()
        archive.return_value.prepare_model.assert_called_once_with()
        self.assertIs(self.session.call_args.kwargs["recall_archive"], archive.return_value)

    def test_recall_dependency_import_failure_does_not_prevent_chat_startup(self) -> None:
        recall = RecallState()
        recall.record("Old question", "Old answer")
        self.repo.load_chat_state.return_value = ChatState([], "", recall=recall)
        with (
            patch(
                "llm_chat.recall.import_module",
                side_effect=[Mock(), Mock(), ImportError("native library missing")],
            ) as imports,
            patch.object(self.workflow, "_print_chat_startup_banner"),
            redirect_stderr(io.StringIO()) as warnings,
        ):
            self.assertEqual(self.workflow.run(self.assets, self.context), 0)

        imports.assert_called_with("fastembed")
        self.session.return_value.run.assert_called_once_with()
        self.assertIs(self.session.call_args.kwargs["initial_recall"], recall)
        self.assertFalse(self.session.call_args.kwargs["recall_archive"].model_ready)
        self.assertEqual(len(recall.pending), 1)
        self.assertIn("Recall unavailable for this session", warnings.getvalue())
        self.assertIn("native library missing", warnings.getvalue())

    def test_cli_rejects_removed_recall_flag(self) -> None:
        with redirect_stderr(io.StringIO()) as stderr, self.assertRaises(SystemExit) as error:
            parse_args(["--recall"])
        self.assertEqual(error.exception.code, 2)
        self.assertIn("unrecognized arguments: --recall", stderr.getvalue())
