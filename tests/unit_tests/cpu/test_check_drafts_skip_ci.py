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

_LABELER = """
"ciflow/a":
  globs: [a/**]
  draft: false
"""

# Its `if:` is set-matrix.yaml's: it skips drafts on pull_request, not on pull_request_target.
_CALLED_WORKFLOW = """
on: workflow_call
jobs:
  set:
    if: github.event_name != 'pull_request' || github.event.pull_request.draft == false
    runs-on: x
"""

_PASSES = """
on:
  pull_request:
    types: [opened, synchronize, reopened, ready_for_review]
  push:
    branches: [main]
  schedule:
    - cron: '0 0 * * *'
jobs:
  gated:
    if: ${{ !github.event.pull_request.draft }}
    runs-on: x
  behind_gated:
    needs: gated
    runs-on: x
  calls_gated:
    uses: ./.github/workflows/called.yaml
  behind_called:
    needs: [calls_gated]
    runs-on: x
"""

_PASSES_CLOSED_ONLY = """
on:
  pull_request:
    types: [closed]
jobs:
  gated:
    if: ${{ !github.event.pull_request.draft }}
    runs-on: x
"""

_JOB_HAS_NO_DRAFT_CHECK = """
on:
  pull_request:
    types: [opened, synchronize, reopened, ready_for_review]
jobs:
  build:
    runs-on: x
"""

_STATUS_FUNCTION_BEHIND_GATED_JOB = """
on:
  pull_request:
    types: [opened, synchronize, reopened, ready_for_review]
jobs:
  gated:
    if: ${{ !github.event.pull_request.draft }}
    runs-on: x
  report:
    needs: gated
    if: ${{ Always() }}
    runs-on: x
"""

_PULL_REQUEST_TARGET_CALLS_SET_MATRIX = """
on:
  pull_request_target:
    types: [opened, synchronize, reopened, ready_for_review]
jobs:
  calls_set_matrix:
    uses: ./.github/workflows/called.yaml
"""

_NO_READY_FOR_REVIEW = """
on: [pull_request]
jobs:
  gated:
    if: ${{ !github.event.pull_request.draft }}
    runs-on: x
"""

_BARE_PUSH = """
on: push
jobs:
  build:
    runs-on: x
"""

_CATCH_ALL_PUSH = """
on:
  push:
    branches: ['**']
jobs:
  build:
    runs-on: x
"""

_UNKNOWN_EVENT = """
on:
  pull_request_review:
    types: [submitted]
jobs:
  build:
    runs-on: x
"""

_NO_PR_EVENT = """
on: workflow_dispatch
jobs:
  build:
    runs-on: x
"""


@pytest.mark.parametrize(
    "workflow, labeler, expected_error",
    [
        pytest.param(_PASSES, _LABELER, None, id="passes"),
        pytest.param(_PASSES_CLOSED_ONLY, _LABELER, None, id="passes_closed_only"),
        pytest.param(
            _JOB_HAS_NO_DRAFT_CHECK,
            _LABELER,
            "job `build` can run on a draft",
            id="job_has_no_draft_check",
        ),
        pytest.param(
            _STATUS_FUNCTION_BEHIND_GATED_JOB,
            _LABELER,
            "job `report` can run on a draft",
            id="status_function_behind_gated_job",
        ),
        pytest.param(
            _PULL_REQUEST_TARGET_CALLS_SET_MATRIX,
            _LABELER,
            "job `calls_set_matrix` can run on a draft PR's `pull_request_target`",
            id="pull_request_target_calls_set_matrix",
        ),
        pytest.param(
            _NO_READY_FOR_REVIEW,
            _LABELER,
            "has no `ready_for_review`",
            id="no_ready_for_review",
        ),
        pytest.param(
            _BARE_PUSH, _LABELER, "`push` runs on every branch", id="bare_push"
        ),
        pytest.param(
            _CATCH_ALL_PUSH,
            _LABELER,
            "`push` runs on every branch",
            id="catch_all_push",
        ),
        pytest.param(
            _UNKNOWN_EVENT,
            _LABELER,
            "`pull_request_review` is not a known event",
            id="unknown_event",
        ),
        pytest.param(
            _NO_PR_EVENT,
            '"ciflow/a": [a/**]',
            "`ciflow/a` has no `draft: false`",
            id="label_rule_has_no_draft_false",
        ),
    ],
)
def test_find_errors(tmp_path, workflow, labeler, expected_error):
    workflows_dir = tmp_path / ".github" / "workflows"
    workflows_dir.mkdir(parents=True)
    (workflows_dir / "new.yaml").write_text(workflow)
    (workflows_dir / "called.yaml").write_text(_CALLED_WORKFLOW)
    (tmp_path / ".github" / "labeler.yml").write_text(labeler)

    errors = check_drafts_skip_ci.find_errors(repo_root=tmp_path)

    if expected_error is None:
        assert errors == []
    else:
        assert len(errors) == 1
        assert expected_error in errors[0]
