from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from llm_chat.cli import (
    ChatCliError,
    GenerationSettings,
    RoleplayAssets,
    parse_args,
    read_required_text,
)


class GenerationSettingsTests(unittest.TestCase):
    def test_load_generation_settings(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            file_path = Path(tmp_dir) / "generation.json"
            file_path.write_text(
                json.dumps(
                    {
                        "temperature": 0.8,
                        "top_p": 0.9,
                        "min_p": 0.05,
                        "repeat_penalty": 1.1,
                        "presence_penalty": 0.1,
                        "frequency_penalty": 0.2,
                        "max_tokens": 200,
                    }
                ),
                encoding="utf-8",
            )

            settings = GenerationSettings.from_json_file(file_path)

        self.assertEqual(settings.max_tokens, 200)
        self.assertAlmostEqual(settings.temperature, 0.8)

    def test_missing_required_keys_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            file_path = Path(tmp_dir) / "generation.json"
            file_path.write_text(json.dumps({"temperature": 0.8}), encoding="utf-8")

            with self.assertRaises(ChatCliError):
                GenerationSettings.from_json_file(file_path)


class RoleplayAssetsTests(unittest.TestCase):
    def test_character_name_is_parsed(self) -> None:
        assets = RoleplayAssets(system_prompt="foo", character_profile="Name: Mira\nRole: PI")
        self.assertEqual(assets.character_name, "Mira")


class CliValidationTests(unittest.TestCase):
    def test_parse_args_rejects_non_positive_port(self) -> None:
        with self.assertRaises(SystemExit):
            parse_args(["--port", "0"])


class ReadRequiredTextTests(unittest.TestCase):
    def test_read_required_text_rejects_empty_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            file_path = Path(tmp_dir) / "empty.txt"
            file_path.write_text("\n", encoding="utf-8")
            with self.assertRaises(ChatCliError):
                read_required_text(file_path)

    def test_read_required_text_provides_helpful_error_on_missing_file(self) -> None:
        file_path = Path("/nonexistent/path/to/file.txt")
        with self.assertRaises(ChatCliError) as ctx:
            read_required_text(file_path)
        error: ChatCliError = ctx.exception
        self.assertIn("not found", error.message)
        self.assertTrue(len(error.hints) > 0, "Should provide helpful hints")

    def test_read_required_text_provides_helpful_error_on_empty_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            file_path = Path(tmp_dir) / "empty.txt"
            file_path.write_text("", encoding="utf-8")
            with self.assertRaises(ChatCliError) as ctx:
                read_required_text(file_path)
            error: ChatCliError = ctx.exception
            self.assertIn("empty", error.message)
            self.assertTrue(len(error.hints) > 0, "Should provide helpful hints")


class ChatCliErrorTests(unittest.TestCase):
    def test_error_with_hints_formats_message(self) -> None:
        error = ChatCliError(
            "Something went wrong",
            hints=["Try this", "Or try that"],
        )
        formatted = str(error)
        self.assertIn("Something went wrong", formatted)
        self.assertIn("Try this", formatted)
        self.assertIn("Or try that", formatted)

    def test_error_with_log_path_includes_reference(self) -> None:
        log_path = Path("/tmp/server.log")
        error = ChatCliError(
            "Server failed",
            hints=["Check logs"],
            log_path=log_path,
        )
        formatted = str(error)
        self.assertIn(str(log_path), formatted)

    def test_error_message_property_accessible(self) -> None:
        msg = "Test message"
        error = ChatCliError(msg, hints=["hint1"])
        self.assertEqual(error.message, msg)
        self.assertEqual(error.hints, ["hint1"])


class GenerationSettingsErrorTests(unittest.TestCase):
    def test_invalid_json_provides_helpful_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            file_path = Path(tmp_dir) / "bad.json"
            file_path.write_text("{invalid json", encoding="utf-8")
            with self.assertRaises(ChatCliError) as ctx:
                GenerationSettings.from_json_file(file_path)
            error: ChatCliError = ctx.exception
            self.assertIn("Invalid JSON", error.message)
            self.assertTrue(len(error.hints) > 0, "Should provide helpful hints")

    def test_non_dict_json_provides_helpful_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            file_path = Path(tmp_dir) / "array.json"
            file_path.write_text("[]", encoding="utf-8")
            with self.assertRaises(ChatCliError) as ctx:
                GenerationSettings.from_json_file(file_path)
            error: ChatCliError = ctx.exception
            self.assertIn("JSON object", error.message)
            self.assertTrue(len(error.hints) > 0, "Should provide helpful hints")

    def test_missing_keys_error_lists_missing_keys(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            file_path = Path(tmp_dir) / "incomplete.json"
            file_path.write_text(
                json.dumps({"temperature": 0.8, "max_tokens": 100}),
                encoding="utf-8",
            )
            with self.assertRaises(ChatCliError) as ctx:
                GenerationSettings.from_json_file(file_path)
            error: ChatCliError = ctx.exception
            self.assertIn("Missing", error.message)
            self.assertIn("top_p", error.message)  # Check specific missing key is mentioned

    def test_invalid_max_tokens_provides_helpful_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            file_path = Path(tmp_dir) / "bad_tokens.json"
            file_path.write_text(
                json.dumps(
                    {
                        "temperature": 0.8,
                        "top_p": 0.9,
                        "min_p": 0.05,
                        "repeat_penalty": 1.1,
                        "presence_penalty": 0.1,
                        "frequency_penalty": 0.2,
                        "max_tokens": 0,
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(ChatCliError) as ctx:
                GenerationSettings.from_json_file(file_path)
            error: ChatCliError = ctx.exception
            self.assertIn("max_tokens", error.message)
            self.assertTrue(len(error.hints) > 0)


if __name__ == "__main__":
    unittest.main()

