# Publish with synthetic roleplay assets

* Status: proposed

## Context

The interactive chat needs a system prompt and character profile on first run.
A public distribution should use examples that can be shared with any reader.

## Decision Outcome

* Preserve the character profile and revise its explicit passages.
* Keep custom roleplay assets in the ignored `roleplay/local/` directory and
  select them using the existing CLI options.
* Rewrite historical examples to remove private roleplay assets, captured
  sessions, and machine-specific infrastructure examples.

## Consequences

* Existing CLI flags and the character profile format continue to work.
* The default character name and saved-chat scope stay the same.
* Published revisions receive new commit IDs.
