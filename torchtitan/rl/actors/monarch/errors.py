# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Which Monarch call errors mean a generator is gone."""

# TODO(https://github.com/meta-pytorch/monarch/issues/5517): monarch.actor exports ActorError but not
# SupervisionError (through torchmonarch 0.8.1). Import it from there once Monarch does.
from monarch._rust_bindings.monarch_hyperactor.supervision import SupervisionError
from monarch.actor import ActorError

from torchtitan.rl.generator.engine_loop import GeneratorUnavailableError


def is_generator_unavailable(error: Exception) -> bool:
    """Whether ``error`` means its generator is gone: a ``SupervisionError``, or an ``ActorError`` that wraps a
    ``GeneratorUnavailableError``."""
    # Monarch raises SupervisionError for a call to a process that died, froze, or was stopped.
    return isinstance(error, SupervisionError) or (
        isinstance(error, ActorError)
        and isinstance(error.exception, GeneratorUnavailableError)
    )
