#!/usr/bin/env bash
# Install PyTorch (and optional torchvision / torchao) from a PyTorch wheel
# index using uv instead of `pip install --force-reinstall`, avoiding redundant
# re-downloads of unchanged transitive dependencies while still refreshing the
# torch/torchvision wheels.
#
# Usage:
#   bash .github/scripts/install_torch_nightly.sh \
#     --index-url <URL> [--torch-version <VER>] [--with-torchvision] [--with-torchao]

set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "${script_dir}/../.." && pwd)"

index_url=""
torch_version=""
with_torchvision=0
with_torchao=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --index-url)
      [[ $# -ge 2 ]] || { echo "--index-url requires a value" >&2; exit 1; }
      index_url="$2"; shift 2 ;;
    --torch-version)
      [[ $# -ge 2 ]] || { echo "--torch-version requires a value" >&2; exit 1; }
      torch_version="$2"; shift 2 ;;
    --with-torchvision) with_torchvision=1; shift ;;
    --with-torchao) with_torchao=1; shift ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done

if [[ -z "$index_url" ]]; then
  echo "--index-url is required" >&2
  exit 1
fi

torch_spec="torch"
if [[ -n "$torch_version" ]]; then
  torch_spec="torch==${torch_version}"
fi

pkgs=("$torch_spec")
reinstall_flags=(--upgrade-package torch --reinstall-package torch)
if [[ "$with_torchvision" -eq 1 ]]; then
  pkgs+=(torchvision)
  reinstall_flags+=(--upgrade-package torchvision --reinstall-package torchvision)
fi
if [[ "$with_torchao" -eq 1 ]]; then
  pkgs+=(-r "${repo_root}/.github/requirements-torchao.txt")
  reinstall_flags+=(--reinstall-package torchao)
fi

# Under uv's first-index strategy, --extra-index-url has higher priority than
# --index-url: any package name hosted on index_url (torch, torchvision,
# torchao, etc.) resolves exclusively there, while package names absent from
# index_url fall back to PyPI. Scrub all ambient UV_* variables so runner env
# (e.g. UV_DEFAULT_INDEX, UV_TORCH_BACKEND, UV_CONFIG_FILE) cannot override
# index selection.
(
  for v in "${!UV_@}"; do
    unset "$v"
  done
  USE_CPP=0 uv pip install \
    --no-config \
    --python "$(command -v python)" \
    --prerelease=allow \
    --index-strategy first-index \
    "${reinstall_flags[@]}" \
    --index-url https://pypi.org/simple \
    --extra-index-url "$index_url" \
    "${pkgs[@]}"
)
