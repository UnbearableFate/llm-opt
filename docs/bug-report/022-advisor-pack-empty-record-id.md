# Advisor pack fails with an empty record ID

Observed 2026-12-02 in session `advisor-AD-0001` for consultation `AD-0001`.

## Symptom and reproduction

Working directory: `/home/yu/workspace/llm-opt`.

CLI: `/home/yu/workspace/smooth-research/dist/.builds/claude-30623f5f7a920720-262d24ad/plugins/smooth-research/bin/rl`.

`SMOOTH_RESEARCH_SESSION=advisor-AD-0001` and `SMOOTH_RESEARCH_PROJECT=/home/yu/workspace/llm-opt` are set.

Both `rl pack` and `rl pack --for advisor-AD-0001` exit 1 with:

```text
error[INVALID]: unknown record id ''
```

`rl inbox` correctly reports one waiting consultation, and `rl show AD-0001` prints the question and coordinator requester. The shown consultation contains no hypothesis/task target relation. A missing optional target being treated as a record ID is a possible explanation; plugin implementation was not inspected to establish the cause.

## Impact

The advisor cannot obtain its prescribed role/material pack for a project-wide consultation. The underlying consultation and referenced decisions remain readable. Related record: `AD-0001`, requested by `coordinator` at `2026-12-02T10:44:42+00:00`.

## Workaround used

Read the research-advise skill, `rl inbox`, `rl show AD-0001`, all explicitly named decision records, project constraints, hypothesis plans and current experiment records directly. Prepare the advice document and submit it with `rl advise answer AD-0001 --doc <document>`. No plugin code or research state was edited by hand.
