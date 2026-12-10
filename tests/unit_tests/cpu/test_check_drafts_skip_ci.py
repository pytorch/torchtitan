# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import importlib.util
from pathlib import Path

import pytest

_SCRIPT = (
    Path(__file__).resolve().parents[3] / ".github/scripts/check_drafts_skip_ci.py"
)
_spec = importlib.util.spec_from_file_location("check_drafts_skip_ci", _SCRIPT)
assert _spec is not None and _spec.loader is not None
check_drafts_skip_ci = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(check_drafts_skip_ci)

_READY_TYPES = "types: [opened, synchronize, reopened, ready_for_review]"
_GATED_JOB = "gated: {if: '${{ !github.event.pull_request.draft }}', runs-on: x}"
# The form set-matrix.yaml uses: it skips drafts on pull_request, not on pull_request_target.
_SET_MATRIX_JOB = (
    "set: {if: \"github.event_name != 'pull_request' "
    '|| github.event.pull_request.draft == false", runs-on: x}'
)
_DRAFT_SAFE_LABELER = "'ciflow/a': {globs: ['a/**'], draft: false}"


@pytest.mark.parametrize(
    "workflow, labeler, expected_error",
    [
        # Passes: a gated job, a job behind it, a called workflow, a main-only push, a closed-only PR trigger.
        (
            f"on: {{pull_request: {{{_READY_TYPES}}}, push: {{branches: [main]}}, schedule: [{{cron: x}}]}}\n"
            f"jobs: {{{_GATED_JOB}, after: {{needs: gated, runs-on: x}}, "
            "call: {uses: ./.github/workflows/called.yaml}, after_call: {needs: [call], runs-on: x}}",
            _DRAFT_SAFE_LABELER,
            None,
        ),
        (
            f"on: {{pull_request: {{types: [closed]}}}}\njobs: {{{_GATED_JOB}}}",
            _DRAFT_SAFE_LABELER,
            None,
        ),
        # Fails: each rule on its own.
        (
            f"on: {{pull_request: {{{_READY_TYPES}}}}}\njobs: {{build: {{runs-on: x}}}}",
            _DRAFT_SAFE_LABELER,
            "job `build` can run on a draft",
        ),
        (
            f"on: {{pull_request: {{{_READY_TYPES}}}}}\n"
            f"jobs: {{{_GATED_JOB}, report: {{needs: gated, if: '${{{{ Always() }}}}', runs-on: x}}}}",
            _DRAFT_SAFE_LABELER,
            "job `report` can run on a draft",
        ),
        (
            f"on: {{pull_request_target: {{{_READY_TYPES}}}}}\njobs: {{{_SET_MATRIX_JOB}}}",
            _DRAFT_SAFE_LABELER,
            "job `set` can run on a draft PR's `pull_request_target`",
        ),
        (
            f"on: [pull_request]\njobs: {{{_GATED_JOB}}}",
            _DRAFT_SAFE_LABELER,
            "has no `ready_for_review`",
        ),
        (
            "on: push\njobs: {build: {runs-on: x}}",
            _DRAFT_SAFE_LABELER,
            "`push` runs on every branch",
        ),
        (
            "on: {push: {branches: ['**']}}\njobs: {build: {runs-on: x}}",
            _DRAFT_SAFE_LABELER,
            "`push` runs on every branch",
        ),
        (
            "on: {pull_request_review: {types: [submitted]}}\njobs: {build: {runs-on: x}}",
            _DRAFT_SAFE_LABELER,
            "`pull_request_review` is not a known event",
        ),
        (
            "on: workflow_dispatch\njobs: {build: {runs-on: x}}",
            "'ciflow/a': ['a/**']",
            "`ciflow/a` has no `draft: false`",
        ),
    ],
)
def test_find_errors(tmp_path, workflow, labeler, expected_error):
    workflows_dir = tmp_path / ".github" / "workflows"
    workflows_dir.mkdir(parents=True)
    (workflows_dir / "new.yaml").write_text(workflow)
    (workflows_dir / "called.yaml").write_text(
        f"on: workflow_call\njobs: {{{_SET_MATRIX_JOB}}}"
    )
    (tmp_path / ".github" / "labeler.yml").write_text(labeler)

    errors = check_drafts_skip_ci.find_errors(repo_root=tmp_path)

    if expected_error is None:
        assert errors == []
    else:
        assert len(errors) == 1
        assert expected_error in errors[0]
