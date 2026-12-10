#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Fail if a workflow or a pytorch-bot label rule can start a job on a draft PR.

    workflow trigger                     passes when
    pull_request, pull_request_target    every job skips drafts. If `types` has opened, synchronize,
                                         reopened or labeled, it also has `ready_for_review`
    push                                 `branches` or `tags` is set, and no branch is `*` or `**`
    an event in NON_PR_EVENTS            always
    any other event                      never: add the event there, or the file to RUNS_ON_DRAFTS

    `ciflow/*` rule in labeler.yml       passes when it has `draft: false`

A workflow in RUNS_ON_DRAFTS is not checked.
A person can still run a suite on a draft: a `ciflow/*` label added by hand starts it.
"""

import sys
from pathlib import Path

import yaml

# Workflows that may run on a draft PR. Give each one's reason.
RUNS_ON_DRAFTS = {
    # Runs only when a person writes @claude in a comment.
    "claude-code.yml",
    # Runs on a GitHub-hosted runner: a draft gets lint feedback without using the test runners.
    "lint.yaml",
    # Runs on a GitHub-hosted runner, only when the tracker script or its workflow changes.
    "todo_debt_tracker.yaml",
}

PR_EVENTS = {"pull_request", "pull_request_target"}

# Events that a PR's commits, labels and state changes don't fire.
# workflow_call: a called workflow is checked through its callers (`uses:` in _job_skips_drafts).
NON_PR_EVENTS = {
    "issues",
    "release",
    "schedule",
    "workflow_call",
    "workflow_dispatch",
}

# Compared with the `if:` lowercased and its spaces removed, so keep these lowercase and
# unspaced. set-matrix.yaml writes the second form after
# `github.event_name != 'pull_request' ||`, which lets a pull_request_target event through.
DRAFT_CHECKS = {
    "pull_request": (
        "!github.event.pull_request.draft",
        "github.event.pull_request.draft==false",
    ),
    "pull_request_target": ("!github.event.pull_request.draft",),
}
STATUS_FUNCTIONS = ("always()", "cancelled()", "failure()", "success()")


def find_errors(repo_root: Path) -> list[str]:
    """Return one message per workflow trigger, job or label rule that can start a job on a draft PR."""
    errors = []

    for workflow_path in sorted((repo_root / ".github" / "workflows").iterdir()):
        is_workflow = workflow_path.suffix in (".yml", ".yaml")
        if not is_workflow or workflow_path.name in RUNS_ON_DRAFTS:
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
                branches = filters.get("branches") or []
                # No branch or tag filter, or a catch-all branch, also runs on a draft PR's branch.
                if not (branches or filters.get("tags")) or {"*", "**"} & set(branches):
                    errors.append(
                        f"{workflow_path.name}: `push` runs on every branch, a draft "
                        "PR's included. Set `branches` or `tags`."
                    )

            elif event in PR_EVENTS:
                types = filters.get("types") or ["opened", "synchronize", "reopened"]
                types = [types] if isinstance(types, str) else types
                # A trigger for other activity only, such as `closed`, has nothing to start at ready.
                runs_on_open_prs = {"opened", "synchronize", "reopened", "labeled"}
                if runs_on_open_prs & set(types) and "ready_for_review" not in types:
                    errors.append(
                        f"{workflow_path.name}: `{event}` has no `ready_for_review` in "
                        "`types`, so marking a draft ready starts no run."
                    )

                for job_name in workflow["jobs"]:
                    if not _job_skips_drafts(
                        job_name=job_name,
                        jobs=workflow["jobs"],
                        pr_event=event,
                        repo_root=repo_root,
                    ):
                        errors.append(
                            f"{workflow_path.name}: job `{job_name}` can run on a draft "
                            f"PR's `{event}` event. Give it "
                            f"`if: ${{{{ {DRAFT_CHECKS[event][0]} }}}}`, or `needs:` a "
                            "job that has it."
                        )

            elif event not in NON_PR_EVENTS:
                errors.append(
                    f"{workflow_path.name}: `{event}` is not a known event. If a draft PR "
                    "can't fire it, add it to NON_PR_EVENTS. If the workflow has to run "
                    "on drafts, add the file to RUNS_ON_DRAFTS."
                )

    # A labeler rule is a list of globs, or a map with `globs` and an optional `draft`.
    # pytorch-bot adds a rule's label to draft PRs unless the rule has `draft: false`.
    # TODO: pytorch-bot also adds `ciflow/rocm` to any PR with "rocm" in its title, drafts
    # included. That rule is in the bot's code (pytorch/test-infra, autoLabelBot.ts), so this
    # check can't see it. The fix is a draft check there.
    labeler_rules = yaml.safe_load((repo_root / ".github" / "labeler.yml").read_text())
    for label, rule in labeler_rules.items():
        skips_drafts = isinstance(rule, dict) and rule.get("draft") is False
        if label.startswith("ciflow/") and not skips_drafts:
            errors.append(
                f"labeler.yml: `{label}` has no `draft: false`, so pytorch-bot adds it "
                "to draft PRs and its suites run."
            )

    return errors


def _job_skips_drafts(
    job_name: str, jobs: dict, pr_event: str, repo_root: Path
) -> bool:
    """True if a draft PR's `pr_event` can't run this job.

    if: with a draft check             skips
    uses: a workflow of this repo      skips if every job of that workflow skips
    needs: a job that skips            skips, unless its `if:` calls a status function
    """
    job = jobs[job_name]
    condition = "".join(str(job.get("if", "")).lower().split())

    if any(draft_check in condition for draft_check in DRAFT_CHECKS[pr_event]):
        return True

    called_workflow = job.get("uses", "")
    if called_workflow.startswith("./"):
        called_jobs = yaml.safe_load((repo_root / called_workflow).read_text())["jobs"]
        if all(
            _job_skips_drafts(
                job_name=name, jobs=called_jobs, pr_event=pr_event, repo_root=repo_root
            )
            for name in called_jobs
        ):
            return True

    # GitHub skips a job when a job it needs was skipped, unless its `if:` calls a status function.
    if any(status_function in condition for status_function in STATUS_FUNCTIONS):
        return False

    needs = job.get("needs", [])
    needed_job_names = [needs] if isinstance(needs, str) else needs
    return any(
        _job_skips_drafts(
            job_name=name, jobs=jobs, pr_event=pr_event, repo_root=repo_root
        )
        for name in needed_job_names
    )


if __name__ == "__main__":
    errors = find_errors(repo_root=Path(__file__).resolve().parents[2])

    for error in errors:
        print(error, file=sys.stderr)

    if errors:
        print(
            '\nA draft PR starts only the workflows in RUNS_ON_DRAFTS: see "Draft PRs" in tests/README.md.',
            file=sys.stderr,
        )

    sys.exit(1 if errors else 0)
