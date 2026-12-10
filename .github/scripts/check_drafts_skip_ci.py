#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Fail if a workflow or a pytorch-bot label rule can start CI on a draft PR.

    workflow trigger                     passes when
    pull_request, pull_request_target    every job skips drafts, and `types` has `ready_for_review`
    push                                 it sets `branches` or `tags`
    an event in EVENTS_NO_PR_FIRES       always
    any other event                      never: add the event there, or the file to RUNS_ON_DRAFTS

    `ciflow/*` rule in labeler.yml       passes when it has `draft: false`

A person can still run a suite on a draft: a `ciflow/*` label added by hand starts it.
"""

import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]

# Workflows that may run on a draft PR. Give each one's reason.
RUNS_ON_DRAFTS = {
    # Runs only when a person writes @claude in a comment.
    "claude-code.yml",
}

# Events that a PR's commits, labels and state changes don't fire.
EVENTS_NO_PR_FIRES = {
    "issues",
    "release",
    "schedule",
    "workflow_call",
    "workflow_dispatch",
}
PR_EVENTS = {"pull_request", "pull_request_target"}

DRAFT_CHECKS = (
    "!github.event.pull_request.draft",
    "github.event.pull_request.draft == false",
)
STATUS_FUNCTIONS = ("always()", "failure()", "cancelled()")


def _job_skips_drafts(job_name: str, jobs: dict) -> bool:
    """True if a draft PR's `pull_request` event can't run this job.

    if: with a draft check             skips
    uses: a workflow of this repo      skips if every job of that workflow skips
    needs: a job that skips            skips, unless its `if:` calls a status function
    """
    job = jobs[job_name]
    condition = str(job.get("if", ""))

    if any(draft_check in condition for draft_check in DRAFT_CHECKS):
        return True

    called_workflow = job.get("uses", "")
    if called_workflow.startswith("./"):
        called_jobs = yaml.safe_load((REPO_ROOT / called_workflow).read_text())["jobs"]
        if all(_job_skips_drafts(name, called_jobs) for name in called_jobs):
            return True

    # GitHub skips a job when a job it needs was skipped, unless its `if:` calls a status function.
    if any(status_function in condition for status_function in STATUS_FUNCTIONS):
        return False

    needs = job.get("needs", [])
    needed_job_names = [needs] if isinstance(needs, str) else needs
    return any(_job_skips_drafts(name, jobs) for name in needed_job_names)


def main() -> int:
    errors = []

    for workflow_path in sorted((REPO_ROOT / ".github" / "workflows").glob("*.y*ml")):
        if workflow_path.name in RUNS_ON_DRAFTS:
            continue

        workflow = yaml.safe_load(workflow_path.read_text())
        # PyYAML reads the key `on` as the boolean True.
        triggers = workflow.get("on", workflow.get(True))

        # `on:` is one event, a list of events, or a map from each event to its filters.
        if isinstance(triggers, str):
            triggers = [triggers]
        if isinstance(triggers, list):
            triggers = dict.fromkeys(triggers)

        for event, filters in triggers.items():
            filters = filters or {}

            if event == "push":
                # A push with no branch or tag filter runs on every branch, a draft PR's included.
                if "branches" not in filters and "tags" not in filters:
                    errors.append(
                        f"{workflow_path.name}: `push` sets no `branches` or `tags`, "
                        "so it also runs on a draft PR's branch."
                    )

            elif event in PR_EVENTS:
                if "ready_for_review" not in filters.get("types", []):
                    errors.append(
                        f"{workflow_path.name}: `{event}` has no `ready_for_review` in "
                        "`types`, so marking a draft ready starts no run."
                    )

            elif event not in EVENTS_NO_PR_FIRES:
                errors.append(
                    f"{workflow_path.name}: this check can't tell if a draft PR fires "
                    f"`{event}`. Add the event to EVENTS_NO_PR_FIRES or the file to "
                    "RUNS_ON_DRAFTS."
                )

        if PR_EVENTS & triggers.keys():
            for job_name in workflow["jobs"]:
                if not _job_skips_drafts(job_name, workflow["jobs"]):
                    errors.append(
                        f"{workflow_path.name}: job `{job_name}` can run on a draft PR. "
                        f"Add `{DRAFT_CHECKS[0]}` to its `if:`, or `needs:` a job that "
                        "has it."
                    )

    # A labeler rule is a list of globs, or a map with `globs` and an optional `draft`.
    # pytorch-bot adds a rule's label to draft PRs unless the rule has `draft: false`.
    labeler_rules = yaml.safe_load((REPO_ROOT / ".github" / "labeler.yml").read_text())
    for label, rule in labeler_rules.items():
        skips_drafts = isinstance(rule, dict) and rule.get("draft") is False
        if label.startswith("ciflow/") and not skips_drafts:
            errors.append(
                f"labeler.yml: `{label}` has no `draft: false`, so pytorch-bot adds it "
                "to draft PRs and its suites run."
            )

    for error in errors:
        print(error, file=sys.stderr)

    if errors:
        print(
            '\nDraft PRs run no CI: see "Draft PRs" in tests/README.md.',
            file=sys.stderr,
        )

    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
