# Use separate roleplay prompt writing targets

* Status: proposed

## Context

* Visible replies and private thinking both use the character profile.
* Private thinking has a smaller prompt ceiling and omits the visible reply rules.

## Considered Options

* Give authors one combined budget.
* Suggest a token target for each text.

## Decision Outcome

* Suggest 700 tokens for the profile, 400 for the system prompt and 180 for
  the thinking prompt. This leaves room for shared history in both requests.
* Keep these targets advisory across server slot sizes.
* Use an 8,192-token slot as a worked example and pin its visible reply budget.
  Run it on an unused port to avoid reusing a server with a different slot size.

## Consequences

* Authors can see which request grows when they add detail.
* Authors still need to check rendered prompts with the target model.

## Links

* [Writing roleplay prompts](../writing-roleplay-prompts.md)
* [Token budgeting](../token-budgeting.md)
