"""Tests for one-shot story generation."""

# Story tests retain full request/continuation scenarios and signature-compatible local
# clients. Dividing those fixtures by metric counters would hide the end-to-end contract.
# pylint: disable=no-self-use,too-complex,too-many-locals,too-many-public-methods
# pylint: disable=too-many-statements,too-many-try-statements,unused-argument
# pylint: disable=unsubscriptable-object,duplicate-code

from __future__ import annotations

import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from typing import Any
from unittest.mock import patch

from llm_chat.assets import GenerationSettings, StoryAssets, load_story_assets
from llm_chat.cli import (
    DEFAULT_STORY_DEBUG_LOG_PATH,
    DEFAULT_STORY_FACTS_PATH,
    DEFAULT_STORY_GENERATION_PARAMS_PATH,
    DEFAULT_STORY_SETTING_PATH,
    DEFAULT_STORY_SYSTEM_PROMPT_PATH,
    parse_args,
    run,
)
from llm_chat.errors import ChatCliError
from llm_chat.server import SlotInventory
from llm_chat.story import StoryGenerator, StoryGeneratorOptions
from llm_chat.token_counter import CompletionPrompt


class _TokenCounter:
    def __init__(self, message_tokens: int = 20) -> None:
        self.message_tokens = message_tokens

    def count_text_tokens(self, text: str) -> int:
        return max(1, len(text.split()))

    def count_completion_tokens(self, prompt: CompletionPrompt) -> int:
        return self.count_message_tokens(
            prompt.to_request_fields()["messages"], add_generation_prompt=True
        )

    def count_message_tokens(
        self, messages: list[dict[str, str]], *, add_generation_prompt: bool
    ) -> int:
        return self.message_tokens + (2 if add_generation_prompt else 0)


class _StoryClient:
    last_payload: dict[str, Any] | None = None

    def post_json_stream(self, path: str, payload: dict[str, Any]) -> Any:
        _StoryClient.last_payload = payload
        yield "Once "
        yield "upon a generated time."

    def post_json(self, path: str, payload: dict[str, Any]) -> Any:
        raise AssertionError("non-stream fallback should not be used")


class StoryAssetsTests(unittest.TestCase):
    def test_parse_args_uses_default_story_artifact_paths(self) -> None:
        args = parse_args(["story"])

        self.assertEqual(args.mode, "story")
        self.assertEqual(args.story_system_prompt, DEFAULT_STORY_SYSTEM_PROMPT_PATH)
        self.assertEqual(args.setting, DEFAULT_STORY_SETTING_PATH)
        self.assertEqual(args.facts, DEFAULT_STORY_FACTS_PATH)
        self.assertEqual(args.generation_params, DEFAULT_STORY_GENERATION_PARAMS_PATH)
        self.assertFalse(hasattr(args, "story_output"))
        self.assertEqual(args.story_debug_log_file, DEFAULT_STORY_DEBUG_LOG_PATH)
        self.assertEqual(args.story_min_usage_ratio, 0.8)
        self.assertIsNone(args.story_max_continuations)

    def test_parse_args_accepts_story_max_continuations(self) -> None:
        args = parse_args(["story", "--story-max-continuations", "3"])

        self.assertEqual(args.story_max_continuations, 3)

    def test_load_story_assets_uses_builtin_system_prompt_when_not_provided(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            setting = root / "setting.md"
            facts = root / "facts.md"
            setting.write_text("A moonlit city", encoding="utf-8")
            facts.write_text("The bell rings at midnight", encoding="utf-8")

            assets = load_story_assets(setting, facts)

        self.assertIn("creative fiction writer", assets.system_prompt)
        self.assertEqual(assets.setting, "A moonlit city")
        self.assertEqual(assets.facts, "The bell rings at midnight")


class StoryGeneratorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.assets = StoryAssets(
            system_prompt="Write fiction.",
            setting="A lighthouse at the edge of a frozen sea.",
            facts="The keeper is afraid of bells.",
        )
        self.settings = GenerationSettings(
            temperature=0.8,
            top_p=0.9,
            min_p=0.05,
            repeat_penalty=1.1,
            presence_penalty=0.0,
            frequency_penalty=0.0,
            max_tokens=10,
        )

    def test_story_budget_uses_available_context_by_default(self) -> None:
        generator = StoryGenerator(
            self.assets,
            self.settings,
            _StoryClient(),
            _TokenCounter(message_tokens=30),
            options=StoryGeneratorOptions(ctx_size=200, reserved_tokens=25),
        )

        budget = generator.compute_budget(generator.build_messages())

        self.assertEqual(budget.prompt_tokens, 32)
        self.assertEqual(budget.generation_tokens, 143)

    def test_story_prompt_must_leave_generation_room(self) -> None:
        generator = StoryGenerator(
            self.assets,
            self.settings,
            _StoryClient(),
            _TokenCounter(message_tokens=100),
            options=StoryGeneratorOptions(ctx_size=110, reserved_tokens=10),
        )

        with self.assertRaises(ChatCliError) as ctx:
            generator.compute_budget(generator.build_messages())

        self.assertIn("Story prompt leaves no output room", ctx.exception.message)
        self.assertGreaterEqual(len(ctx.exception.hints), 3)

    def test_story_prompt_excludes_character_facts_and_retained_chat_messages(self) -> None:
        generator = StoryGenerator(
            self.assets,
            self.settings,
            _StoryClient(),
            _TokenCounter(),
            options=StoryGeneratorOptions(ctx_size=200, reserved_tokens=10),
        )

        messages = generator.build_messages()
        rendered = "\n".join(message["content"] for message in messages)

        self.assertNotIn("CONVERSATION MEMORY", rendered)
        self.assertIn("## Setting", rendered)
        self.assertIn("## Facts that must be respected", rendered)

    def test_story_prompt_can_include_budget_aware_length_contract(self) -> None:
        generator = StoryGenerator(
            self.assets,
            self.settings,
            _StoryClient(),
            _TokenCounter(),
            options=StoryGeneratorOptions(ctx_size=200, reserved_tokens=10),
        )

        messages = generator.build_messages(generation_tokens_hint=300)
        rendered = "\n".join(message["content"] for message in messages)

        self.assertIn("## Length requirement", rendered)
        self.assertIn("about 240 tokens", rendered)
        self.assertIn("roughly 180 words", rendered)

    def test_verbose_story_generation_writes_debug_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            debug_log = root / "story-debug.log"
            generator = StoryGenerator(
                self.assets,
                self.settings,
                _StoryClient(),
                _TokenCounter(message_tokens=30),
                options=StoryGeneratorOptions(
                    ctx_size=200, reserved_tokens=25, verbose=True, debug_log_path=debug_log
                ),
            )
            stdout = StringIO()

            with redirect_stdout(stdout):
                result = generator.generate()

            self.assertEqual(result, "Once upon a generated time.")
            self.assertEqual(stdout.getvalue(), "Once upon a generated time.\n")
            trace = debug_log.read_text(encoding="utf-8")
            self.assertIn("starting with step story.generate.total", trace)
            self.assertIn("Story request envelope:", trace)
            self.assertIn("Story generation timing:", trace)
            self.assertIn("Story output streamed to terminal:", trace)

            context_snapshot = root / "story-context-window-0001.md"
            budget_snapshot = root / "story-token-budget-0001.md"
            self.assertTrue(context_snapshot.exists())
            self.assertTrue(budget_snapshot.exists())

            context = context_snapshot.read_text(encoding="utf-8")
            self.assertIn("# Story Context Window 0001", context)
            self.assertIn("## Request Options", context)
            self.assertIn("### [1] role=system", context)
            self.assertIn("### [2] role=user", context)
            self.assertIn("A lighthouse at the edge", context)

            budget = budget_snapshot.read_text(encoding="utf-8")
            self.assertIn("# Story Token Budget 0001", budget)
            self.assertIn("- ctx_size: 200", budget)
            self.assertIn("- prompt_tokens: 32", budget)
            self.assertIn("- reserved_tokens: 25", budget)
            self.assertIn("- final_generation_tokens: 143", budget)

    def test_story_generation_warns_below_the_story_usage_target(self) -> None:
        generator = StoryGenerator(
            self.assets,
            self.settings,
            _StoryClient(),
            _TokenCounter(message_tokens=30),
            options=StoryGeneratorOptions(ctx_size=200, reserved_tokens=25),
        )
        stdout = StringIO()
        stderr = StringIO()

        with redirect_stdout(stdout), redirect_stderr(stderr):
            result = generator.generate()

        self.assertEqual(result, "Once upon a generated time.")
        self.assertEqual(stdout.getvalue(), "Once upon a generated time.\n")
        warning_output = stderr.getvalue()
        self.assertIn(
            "warning: story generation ended below the story usage target",
            warning_output,
        )
        self.assertIn("hint: re-run the app", warning_output)

    def test_story_generation_attempts_continuation_for_stop_finish_reason(self) -> None:
        class _ContinuationClient:
            def __init__(self) -> None:
                self.last_stream_finish_reason = "stop"
                self.calls = 0

            def post_json_stream(self, path: str, payload: dict[str, Any]) -> Any:
                self.calls += 1
                if self.calls == 1:
                    yield "First arc."
                    return
                if self.calls == 2:
                    yield "Second arc."
                    return
                yield "Final arc."

            def post_json(self, path: str, payload: dict[str, Any]) -> Any:
                raise AssertionError("non-stream fallback should not be used")

        client = _ContinuationClient()
        generator = StoryGenerator(
            self.assets,
            self.settings,
            client,
            _TokenCounter(message_tokens=30),
            options=StoryGeneratorOptions(ctx_size=200, reserved_tokens=25, max_continuations=2),
        )
        stdout = StringIO()

        with redirect_stdout(stdout):
            result = generator.generate()

        self.assertEqual(client.calls, 3)
        self.assertEqual(result, "First arc.\n\nSecond arc.\n\nFinal arc.")
        self.assertEqual(stdout.getvalue(), "First arc.\n\nSecond arc.\n\nFinal arc.\n")


class StoryCliEndToEndTests(unittest.TestCase):
    def test_story_mode_uses_default_story_artifacts_and_writes_to_stdout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            story_dir = root / "story"
            roleplay_dir = root / "roleplay"
            story_dir.mkdir()
            roleplay_dir.mkdir()
            (story_dir / "system_prompt.txt").write_text(
                "Default story instructions.", encoding="utf-8"
            )
            (story_dir / "setting.md").write_text("Default setting.", encoding="utf-8")
            (story_dir / "facts.md").write_text("Default facts.", encoding="utf-8")
            (roleplay_dir / "generation_params.json").write_text(
                json.dumps(
                    {
                        "temperature": 0.8,
                        "top_p": 0.9,
                        "min_p": 0.05,
                        "repeat_penalty": 1.1,
                        "presence_penalty": 0.0,
                        "frequency_penalty": 0.0,
                        "max_tokens": 10,
                    }
                ),
                encoding="utf-8",
            )
            (story_dir / "generation_params.json").write_text(
                json.dumps(
                    {
                        "temperature": 0.6,
                        "top_p": 0.7,
                        "min_p": 0.03,
                        "repeat_penalty": 1.05,
                        "presence_penalty": 0.2,
                        "frequency_penalty": 0.1,
                        "max_tokens": 99,
                    }
                ),
                encoding="utf-8",
            )
            _StoryClient.last_payload = None
            stdout = StringIO()

            old_cwd = Path.cwd()
            try:
                os.chdir(root)
                with (
                    redirect_stdout(stdout),
                    patch(
                        "llm_chat.cli.SharedLlamaServerGuard.ensure_server_running",
                        return_value="reused",
                    ),
                    patch(
                        "llm_chat.cli.discover_server_slots",
                        return_value=SlotInventory(False, []),
                    ),
                    patch("llm_chat.cli.ManagedServerClient", return_value=_StoryClient()),
                    patch("llm_chat.cli.LlamaCppTokenCounter", return_value=_TokenCounter(20)),
                ):
                    exit_code = run(
                        [
                            "story",
                            "--llama-cpp-path",
                            str(root / "llama.cpp"),
                            "--model",
                            "fake-model.gguf",
                            "--ctx-size",
                            "256",
                            "--story-reserved-tokens",
                            "8",
                        ]
                    )
            finally:
                os.chdir(old_cwd)

            self.assertEqual(exit_code, 0)
            self.assertEqual(stdout.getvalue(), "Once upon a generated time.\n")
            self.assertFalse((root / "generated" / "story.md").exists())
            self.assertIsNotNone(_StoryClient.last_payload)
            assert _StoryClient.last_payload is not None
            rendered = "\n".join(
                message["content"] for message in _StoryClient.last_payload["messages"]
            )
            self.assertIn("Default story instructions.", rendered)
            self.assertIn("Default setting.", rendered)
            self.assertIn("Default facts.", rendered)
            self.assertEqual(_StoryClient.last_payload["temperature"], 0.6)
            self.assertEqual(_StoryClient.last_payload["top_p"], 0.7)

    def test_story_mode_writes_stdout_without_chat_history(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            generation = root / "generation_params.json"
            setting = root / "setting.md"
            facts = root / "facts.md"
            debug_log = root / "story-debug.log"
            history_dir = root / "chats"
            generation.write_text(
                json.dumps(
                    {
                        "temperature": 0.8,
                        "top_p": 0.9,
                        "min_p": 0.05,
                        "repeat_penalty": 1.1,
                        "presence_penalty": 0.0,
                        "frequency_penalty": 0.0,
                        "max_tokens": 10,
                    }
                ),
                encoding="utf-8",
            )
            setting.write_text("A city built on sleeping giants.", encoding="utf-8")
            facts.write_text("The mayor knows the giants are waking.", encoding="utf-8")
            _StoryClient.last_payload = None
            stdout = StringIO()

            with (
                redirect_stdout(stdout),
                patch(
                    "llm_chat.cli.SharedLlamaServerGuard.ensure_server_running",
                    return_value="reused",
                ),
                patch("llm_chat.cli.discover_server_slots", return_value=SlotInventory(False, [])),
                patch("llm_chat.cli.ManagedServerClient", return_value=_StoryClient()),
                patch("llm_chat.cli.LlamaCppTokenCounter", return_value=_TokenCounter(20)),
            ):
                exit_code = run(
                    [
                        "story",
                        "--llama-cpp-path",
                        str(root / "llama.cpp"),
                        "--model",
                        "fake-model.gguf",
                        "--ctx-size",
                        "256",
                        "--generation-params",
                        str(generation),
                        "--setting",
                        str(setting),
                        "--facts",
                        str(facts),
                        "--story-reserved-tokens",
                        "8",
                        "--verbose",
                        "--story-debug-log-file",
                        str(debug_log),
                        "--chat-history-dir",
                        str(history_dir),
                    ]
                )

            self.assertEqual(exit_code, 0)
            self.assertIn("Once upon a generated time.\n", stdout.getvalue())
            self.assertFalse((root / "story.md").exists())
            trace = debug_log.read_text(encoding="utf-8")
            self.assertIn("Story request envelope:", trace)
            self.assertIn("Story generation timing:", trace)
            self.assertTrue((root / "story-context-window-0001.md").exists())
            self.assertTrue((root / "story-token-budget-0001.md").exists())
            self.assertFalse(history_dir.exists())
            self.assertIsNotNone(_StoryClient.last_payload)
            assert _StoryClient.last_payload is not None
            self.assertEqual(_StoryClient.last_payload["max_tokens"], 226)
            rendered = "\n".join(
                message["content"] for message in _StoryClient.last_payload["messages"]
            )
            self.assertNotIn("CONVERSATION MEMORY", rendered)


if __name__ == "__main__":
    unittest.main()
