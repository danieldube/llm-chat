# Report recall per turn in verbose mode

* Status: proposed

## Context

* Debugging recall requires seeing what the model requested, what the search
  returned, and what the answer prompt actually contained.

## Considered Options

* Log individual events. Preserves timing but scatters one turn across the trace.
* Append a summary to the existing verbose debug log. Keeps each turn together.
* Print to the terminal. Keeps the summary visible alongside dialogue.

## Decision Outcome

* Append a per-turn summary to the chat debug log in verbose mode. Include
  control replies, retrieved excerpts, and admitted recall for each answer prompt.
* Read admitted recall from actual completion payloads so continuations and
  fallback replies report the context they received.

## Consequences

* The verbose debug log can contain text from older turns.

## Links

* [Chat workflow](../../src/llm_chat/chat.py).
