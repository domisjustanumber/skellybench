# Size limits of a decision log

This file is part of the skill [`change-decision-log`](SKILL.md). Read it when
`tools/check_decision_log.py` warns about a limit, and before a PR raises a limit.
`tools/check_decision_log.py` gives each limit. Its docstring states them.

- Put long evidence in a tracked file in `evidence/` of the log folder, and link to it.
- A PR that raises a limit of `tools/check_decision_log.py`, in the tool or in `[check_decision_log]`
  of `kit.toml`, must add an entry.
- When the read path or an index is at 90% of its limit or more, first absorb each accepted entry
  whose rules the absorb documents state. Then write each rule that no absorb document states in the
  absorb document where it belongs, and absorb its entry.

## Facts that stay in the repository

Open work goes in the list of the user (section 5 of the root `AGENTS.md`). These facts about the
present code stay in the normative document that owns the code:

1. A fact that is not verified on another system goes in its list of facts not verified.
2. A low review finding goes in its list of weak points.

The normative documents of this repository are these: `src/skellybench/REPORT_CONTRACT.md` and `docs/api_documentation.md`. Each of them holds its own
lists. When a normative document has no such list, add it as a subsection of a last section "Not built,
not verified, weak points".
