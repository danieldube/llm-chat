# Remove temporary saved-chat files after a failed write

* Status: proposed

## Context

* A failed write or replacement can leave a temporary copy of the full transcript.

## Considered Options

* Leave the temporary file for manual recovery. Rejected because it contains an unnecessary
  copy of the user's transcript.
* Surface cleanup failure instead of the save error. Rejected because it would obscure why the
  commit failed.

## Decision Outcome

* Attempt to unlink the temporary file when saving exits, even if the write failed.
* Preserve the underlying save error if cleanup fails.

## Consequences

* A failed replacement leaves the prior saved chat available for reopening.

## Links

* [Saved chat writer](../../src/llm_chat/history.py)
