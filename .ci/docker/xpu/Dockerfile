# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# XPU builds on top of pytorch's official XPU CI image, which already ships the
# Intel GPU driver, oneAPI toolchain, conda and the jenkins CI user. Only the
# torchtitan Python dependencies are layered on; torch itself is installed at
# test time from the nightly xpu index, same as the CUDA/ROCm flows.
ARG BASE_IMAGE

FROM ${BASE_IMAGE}

# The base image's py_3.11 env pins numpy-1-era pandas/scipy, which the xpu
# nightly torch wheel breaks by upgrading numpy to 2.x. Build a fresh py_3.12
# env instead (matching the CUDA flow's PYTHON_VERSION) so every dependency is
# resolved against the same numpy major. CI scripts activate `conda env list`'s
# last entry, so remove the base image's envs and assert ours is selected.
ARG PYTHON_VERSION=3.12
COPY --chown=jenkins:jenkins requirements.txt requirements-dev.txt /tmp/
USER jenkins

RUN ENV_PREFIX="/opt/conda/envs/py_${PYTHON_VERSION}" \
    && /opt/conda/bin/conda create -p "${ENV_PREFIX}" -y "python=${PYTHON_VERSION}" pip \
    && for env in /opt/conda/envs/*; do \
         if [ "${env}" != "${ENV_PREFIX}" ]; then \
           /opt/conda/bin/conda env remove -y -p "${env}" || exit 1; \
         fi; \
       done \
    && test "$(/opt/conda/bin/conda env list --json | jq -r '.envs | .[-1]')" = "${ENV_PREFIX}" \
    && "${ENV_PREFIX}/bin/python" -m pip install --no-cache-dir \
        -r /tmp/requirements.txt \
        -r /tmp/requirements-dev.txt \
    && /opt/conda/bin/conda clean -ya \
    && rm /tmp/requirements.txt /tmp/requirements-dev.txt

CMD ["bash"]
