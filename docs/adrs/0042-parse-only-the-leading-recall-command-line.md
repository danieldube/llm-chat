# Parse only the leading recall command line

* Status: proposed

## Context

* A model emitted a valid recall command followed by roleplay prose.
  The command was withheld from the terminal but rejected by the parser.

## Considered Options

* Require the entire reply to be the command. Rejects any trailing prose.
* Parse the first line only. Accepts the command while discarding trailing text.
* Search all output for commands. Risks interpreting commands embedded in prose.

## Decision Outcome

* Parse one complete command on the first nonblank line. Ignore later lines
  from that completion and request an answer after evidence selection.

## Consequences

* Extra prose and later commands do not execute or become the visible reply.

## Links

* Refines [ADR 0022](0022-parse-recall-using-a-leading-command-marker.md).
