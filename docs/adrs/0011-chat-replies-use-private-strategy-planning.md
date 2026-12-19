# Chat Replies Use Private Strategy Planning

* Status: superseded by [ADR 0018](0018-bound-private-planning-and-fall-back-to-direct-replies.md)

## Context and Problem Statement

Interactive chat can use a short private strategy to guide visible replies.

## Considered Options

* Use a three-stage private plan with one retry.
* Other options considered were lost.

## Decision Outcome

Chat privately generates three candidates, compares them, and condenses the selected
strategy into a short instruction. This original decision allowed one retry and
treated planning failure as terminal. Only compact strategy memory is saved.
Use `--disable-thinking` to generate direct replies.

[ADR 0018](0018-bound-private-planning-and-fall-back-to-direct-replies.md) now defines direct fallback when planning fails.

## Links

* The original date and deciders were lost.
