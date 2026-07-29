# 0011 - Chat Replies Use Private Strategy Planning

Chat replies use a three-stage private plan by default: three candidates, comparison,
and a compact selected instruction. This is more constrained than free-form reasoning
and more reliable than direct replies alone. Planning is never displayed; it retries once
and fails rather than producing an unplanned reply. `--disable-thinking` preserves
compatibility. Only compact selected-strategy memory is persisted.
