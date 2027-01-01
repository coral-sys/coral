//! **What a start asks of DeepSeek-V4's weights on the mesh**, without one of them: the engine's
//! own check at startup (`check_startup`) over made-up files that have every tensor which the model
//! names, in the number format and the shape that it names. They are full of zeros, and of ones
//! where the numbers are scales: byte 0 of a scale is a number that a chip would round to 0, and a
//! start refuses it. So a yes says that the load plan reads all that the model lists, each at its
//! place, and that no other plan reads a weight from the host; that the published files have these
//! tensors is held against their own headers, outside of this repository, by the list that
//! `V4_WEIGHTS_LIST` names a file for.
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]
#[path = "support/v4_eight_stand_ins.rs"]
#[allow(dead_code, reason = "each program asks its own part of it")]
mod v4_eight_stand_ins;
#[path = "support/v4_mesh_plans.rs"]
#[allow(dead_code, reason = "each program asks its own part of it")]
mod v4_mesh_plans;

use coral_format_tensor::safetensors::Safetensors;
use coral_plan_ir::each_part::Threaded;
use coral_plan_ir::model::{CheckpointTensorData, ModelData};
use coral_plan_verifier::model_wire::model_of;
use coral_planner_lm::plan::PlanRole;
use coral_rewrite_deepseek4::lists::V4MeshOperators;
use coral_runtime_execution::session::opened::check_startup;
use coral_runtime_execution::session::opened::weight_limits::check_weight_limits;
use coral_runtime_plugin::plugin::checkpoint::file::CheckpointFile;
use coral_runtime_plugin::plugin::checkpoint::pieces::digest_of;
use coral_server_command::read_files;
use coral_tcb::digest::{sha256, Sha256, PIECE};
use coral_test_plans::libraries::V4Codecs;
use coral_test_plans::read::checked;
use std::collections::BTreeMap;
use std::fmt::Write;
use std::sync::Arc;
use std::time::Instant;
use v4_mesh_plans::{built, model, Of};
use vstd::prelude::Ghost;

/// The most bytes of a made-up file, but for a tensor that is longer.
const FILE: u64 = 1 << 30;

/// The threads of the check.
const THREADS: u64 = 16;

/// The bytes of a number in the file's format `dtype`.
fn bytes_of(dtype: &str) -> u64 {
    match dtype {
        "I64" => 8,
        "F32" | "I32" => 4,
        "BF16" => 2,
        "I8" | "U8" | "F8_E4M3" | "F8_E8M0" => 1,
        other => panic!("no width is known for {other}"),
    }
}

/// Every tensor that the model names, with its number format, by its name.
fn tensors(m: &ModelData) -> BTreeMap<&str, (&str, &[u64])> {
    let mut all = BTreeMap::new();
    for source in &m.weights {
        let codes = source.tensors.iter().map(|t| (t, &source.dtype));
        let scales = source.scales.iter();
        let scales = scales.flat_map(|s| s.tensors.iter().map(move |t| (t, &s.dtype)));
        for (CheckpointTensorData { name, shape }, dtype) in codes.chain(scales) {
            let had = all.insert(&name[..], (&dtype[..], &shape[..]));
            assert!(
                had.is_none_or(|x| x == (&dtype[..], &shape[..])),
                "{name} in two forms"
            );
        }
    }
    all
}

/// A made-up file.
struct Made {
    /// Its header, the length word included.
    header: Vec<u8>,
    /// The bytes of its data.
    len: usize,
    /// What each of them is: `ONE` in a file of scales, else 0.
    byte: u8,
}

/// The byte of a scale of 1.
const ONE: u8 = 127;

/// The tensors `all` as files, the scales in files of their own.
fn files(all: &BTreeMap<&str, (&str, &[u64])>) -> Vec<Made> {
    let (mut made, mut list, mut at) = (vec![], vec![], 0);
    for byte in [0, ONE] {
        let close = |list: &mut Vec<String>, at: &mut u64| {
            let json = format!("{{{}}}", list.join(",")).into_bytes();
            let mut header = (json.len() as u64).to_le_bytes().to_vec();
            header.extend(json);
            list.clear();
            Made {
                header,
                len: std::mem::take(at) as usize,
                byte,
            }
        };
        let of = |dtype: &str| if dtype == "F8_E8M0" { ONE } else { 0 };
        for (name, (dtype, shape)) in all.iter().filter(|(_, (d, _))| of(d) == byte) {
            let bytes = shape.iter().product::<u64>() * bytes_of(dtype);
            if at > 0 && at + bytes > FILE {
                made.push(close(&mut list, &mut at));
            }
            let to = at + bytes;
            let sides: Vec<String> = shape.iter().map(u64::to_string).collect();
            let shape = sides.join(",");
            list.push(format!(
                r#""{name}":{{"dtype":"{dtype}","shape":[{shape}],"data_offsets":[{at},{to}]}}"#
            ));
            at = to;
        }
        made.push(close(&mut list, &mut at));
    }
    made
}

/// The digest of the file `header` and then `data`, where `piece` is the digest of a whole piece of
/// `data`: its bytes are all the same, so all its whole pieces have one, and it is summed once. The
/// layers of each kind hold this against the digest that a server computes.
fn digest_by_piece(header: &[u8], data: &[u8], piece: &[u8; 32]) -> [u8; 32] {
    let (first, len) = (header.len(), header.len() + data.len());
    let pieces = (0..len).step_by(PIECE).map(|lo| (lo, len.min(lo + PIECE)));
    let list = pieces.fold(Sha256::start(), |list, (lo, hi)| {
        if lo >= first && hi - lo == PIECE {
            return list.update(piece);
        }
        let head = &header[lo.min(first)..hi.min(first)];
        let rest = &data[lo.saturating_sub(first)..hi.saturating_sub(first)];
        list.update(&Sha256::start().update(head).update(rest).finish())
    });
    list.finish()
}

fn takes(whole: bool) {
    let token_model = model(whole);
    // The threads of the check keep both as long as they like.
    let m: &'static ModelData = Box::leak(Box::new(model_of(token_model.reference.data.clone())));
    let p = built(
        &token_model,
        Of {
            whole,
            merged: true,
        },
    );
    let d: &'static _ = Box::leak(Box::new(checked(&p.deployment)));
    let load = p.plans.iter().position(|o| o.role == PlanRole::Load);
    let load = load.expect("a plan loads");
    let all = tensors(m);
    if let Ok(to) = std::env::var("V4_WEIGHTS_LIST") {
        let mut text = String::new();
        for (name, (dtype, shape)) in &all {
            writeln!(text, "{name}\t{dtype}\t{shape:?}").expect("a text");
        }
        std::fs::write(to, text).expect("the list is written");
    }
    let made = files(&all);
    let bytes: usize = made.iter().map(|f| f.len).sum();
    println!(
        "WEIGHTS {} of the model, {} tensors, {bytes} bytes in {} files",
        m.weights.len(),
        all.len(),
        made.len()
    );
    let from = Instant::now();
    let [zeros, ones] = [0, ONE].map(|byte| sha256(&vec![byte; PIECE]));
    let opened = read_files(&made, |Made { header, len, byte }| {
        // Zeros that nobody wrote take no memory.
        let mut data = vec![0_u8; *len];
        if *byte != 0 {
            data.fill(*byte);
        }
        let piece = if *byte == 0 { &zeros } else { &ones };
        let digest = digest_by_piece(header, &data, piece);
        if !whole {
            assert_eq!(Some(digest), digest_of(header, &data), "another digest");
        }
        let data = Arc::new(data);
        let file = CheckpointFile::<Safetensors>::check_digest(header, data, digest, &digest);
        file.map(|f| (f, digest))
    });
    let (loaded, pins): (Vec<_>, Vec<_>) = opened
        .unwrap_or_else(|e| panic!("a made-up file: {e:?}"))
        .into_iter()
        .unzip();
    println!("FILES summed in {:.1} s", from.elapsed().as_secs_f64());
    let from = Instant::now();
    let hands = Threaded { most: THREADS };
    let opened = check_startup::<Safetensors, V4Codecs, _>(m, d, load, &loaded, &pins, &hands);
    println!(
        "STARTUP over the weights: {:?}, {:.1} s",
        opened.as_ref().err(),
        from.elapsed().as_secs_f64()
    );
    let opened = opened.unwrap_or_else(|e| panic!("{e:?}"));
    let limits = check_weight_limits::<Safetensors, V4MeshOperators, V4Codecs>(
        m,
        d,
        &loaded,
        &opened,
        Ghost::assume_new(),
    );
    println!("LIMITS {:?}", limits.as_ref().err());
    limits.unwrap_or_else(|e| panic!("{e:?}"));
}

#[test]
fn a_start_finds_the_weights_of_one_layer_of_each_kind() {
    takes(false);
}

#[test]
#[ignore = "all 43 layers: half a minute to a minute, in a release build"]
fn a_start_finds_the_weights_of_all_layers() {
    takes(true);
}
