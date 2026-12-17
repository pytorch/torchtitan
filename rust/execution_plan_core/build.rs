// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

//! Build script compiling the single-source-of-truth Protobuf schema using pure-Rust `protox`.
//!
//! # Purpose and Design Rationale
//! Compiles `../../torchtitan/distributed/execution_plan/schema/execution_plan.proto` without
//! requiring an external `protoc` binary:
//! 1. Emits the binary `FileDescriptorSet` into `$OUT_DIR/descriptor.bin` so Rust embeds the
//!    exact descriptor bytes and exports them to Python's `DescriptorPool`.
//! 2. Generates strongly typed `prost` Rust structs into `$OUT_DIR/execution_plan.v3.rs`.

use prost::Message;
use std::env;
use std::fs;
use std::path::PathBuf;

fn main() {
    let manifest_dir =
        PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR must be set"));
    let schema_dir = manifest_dir
        .join("../../torchtitan/distributed/execution_plan/schema")
        .canonicalize()
        .expect("schema directory must exist");
    let proto_file = schema_dir.join("execution_plan.proto");

    println!("cargo:rerun-if-changed={}", proto_file.display());

    let fds = protox::compile([&proto_file], [&schema_dir])
        .expect("protox failed to compile execution_plan.proto");

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR must be set"));
    let descriptor_path = out_dir.join("descriptor.bin");
    fs::write(&descriptor_path, fds.encode_to_vec())
        .expect("failed to write compiled FileDescriptorSet to OUT_DIR/descriptor.bin");

    let mut config = prost_build::Config::new();
    config.btree_map(["."]);
    config
        .compile_fds(fds)
        .expect("prost_build failed to generate Rust structs from FileDescriptorSet");
}
