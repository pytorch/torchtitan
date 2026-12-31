# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Helpers shared by the TorchFT experiment's tests."""

import socket
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist


needs_reconfigure = pytest.mark.skipif(
    not hasattr(dist.ProcessGroup, "reconfigure"),
    reason="requires native process group reconfigure (PyTorch 2.14 or newer)",
)


@pytest.fixture
def torchft_on_loopback():
    """Import torchft, with the ManagerServer and the checkpoint server of the
    Managers listening on loopback. TorchFT binds both on all interfaces; the
    patches fail if their targets change. The
    other listeners of the tests are TCPStores from loopback_store and the
    Lighthouse, which the tests bind on loopback."""
    torchft = pytest.importorskip("torchft")
    from http.server import ThreadingHTTPServer

    from torchft.checkpointing import http_transport

    manager_server = torchft.manager.ManagerServer

    def loopback_manager_server(*, bind, **kwargs):
        # Fail if TorchFT changes its bind, instead of listening on it.
        assert bind.startswith("[::]:"), bind
        return manager_server(bind=bind.replace("[::]", "127.0.0.1"), **kwargs)

    class LoopbackHTTPServer(ThreadingHTTPServer):
        def __init__(self, server_address, handler):
            super().__init__(("127.0.0.1", 0), handler)

    def address(transport):
        loopback, port = transport._server.socket.getsockname()
        return f"http://{loopback}:{port}/checkpoint/"

    with (
        patch.object(torchft.manager, "ManagerServer", loopback_manager_server),
        patch.object(http_transport, "_IPv6HTTPServer", LoopbackHTTPServer),
        patch.object(http_transport.HTTPTransport, "address", address),
    ):
        yield torchft


def loopback_store():
    """A TCPStore server that listens on loopback."""
    listener = socket.create_server(("127.0.0.1", 0))
    return torch.distributed.TCPStore(
        "127.0.0.1",
        listener.getsockname()[1],
        is_master=True,
        wait_for_workers=False,
        master_listen_fd=listener.detach(),
        use_libuv=False,
    )
