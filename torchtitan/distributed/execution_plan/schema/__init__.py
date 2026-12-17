# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Single-source-of-truth Protobuf schema and binary wire codec for ExecutionPlan.

Purpose and Design Rationale
----------------------------
Provides the typed Protobuf schema (``execution_plan.proto``) and dynamic descriptor-backed
Python codec (``ProtoCodec``) loaded directly from the compiled Rust extension's embedded
``FileDescriptorSet`` bytes. Eliminates checked-in generated ``_pb2.py`` drift and ensures
Rust and Python always speak the exact same binary wire format.

Public API Overview
-------------------
- ``ProtoCodec``: Stateful descriptor-pool codec converting between Python IR dataclasses
  (``ir.py`` / ``config.py``) and binary Protobuf messages for ``execution_plan.v3``.
- ``load_proto_codec()``: Convenience factory loading ``ProtoCodec`` from ``load_rust_core()``.

Example
-------
>>> from torchtitan.distributed.execution_plan.schema import load_proto_codec
>>> codec = load_proto_codec()  # doctest: +SKIP
"""

from torchtitan.distributed.execution_plan.schema.codec import (
    ProtoCodec,
    load_proto_codec,
)

__all__ = [
    "ProtoCodec",
    "load_proto_codec",
]
