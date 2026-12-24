# E3SY — skellybench takes the agents and ADR kit

**Status:** accepted, 2026-12-23 (user).

## Decision

1. **Kit.** This repository takes the agents and ADR kit of freemocap/project. `kit.toml` gives the
   kit commit, the values and the skipped units.
2. **Binding documents.** `src/skellybench/REPORT_CONTRACT.md` and `docs/api_documentation.md` are
   normative. When the code and one of them do not agree, the document is correct.
3. **PRs.** Each PR goes to `main`. Code, docs and CI go in separate PRs. A change of the report format
   carries its binding documents in the same PR.
4. **Push.** The user gives a standing approval to push a branch, until the user withdraws it. It does
   not cover a push to `main`, a force-push, a PR or a merge.
5. **Language.** The documentation uses ASD-STE100 Simplified Technical English.
6. **Modules.** `research/` is the only module with its own log.
7. **Skipped parts.** `skip` in `kit.toml` lists the units:
   - The UI style rules. The repository has no app UI. It has only generated report pages.
   - The rules for other systems and the certify tree rule. The repository has no certify self-test.
   - The rule for file formats. No code here reads or writes a file of a skellyspecs spec. Take this
     unit in the change that adds a reader for the skellytracker timing or tap files.
   - The version tools and the change notes. Consumers pin a commit, and `CHANGELOG.md` is written by
     hand. `tools/release.py` stays, because a hook runs its check.
8. **Local research data.** `research/human-dataset-coverage/` stays on the computer of the user. Git
   ignores it.

## Reason

- The other FreeMoCap repositories use the same kit, so one set of rules applies to all of them.
- The report format has readers in other repositories. A binding document tells them what is stable.
- The research data has estimated attributes of real people for each image ID, and data from sources
  that do not permit distribution. This repository is public.

## Not repeated

- Do not add a file of `research/human-dataset-coverage/` to git, also not a part of it. A public note
  can give only the overall findings, with no data for one person. The user reviews it first.
