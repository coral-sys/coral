//! **A real session on the example's deployment**: `block_reaches` opens it over the CPU backend
//! and serves one request of two rounds. It answers `true` for the example's kernel and prompt, and
//! `false` for a kernel that gives other blocks and for another prompt. A test: it proves nothing.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "a test: a broken setup must stop it"
)]
use coral_simulated_backend::backend::{CpuBackend, CpuOpener, CpuRanges};
use coral_runtime_session::execution_state::calls::SessionOptions;
use coral_runtime_session::execution_state::several::MultiGpuLimits;
use coral_runtime_execution::session::control::SessionNumber;
use coral_runtime_execution::session::path::open::PathSizes;
use coral_runtime_execution::session::path::place::place_allocation_ranges;
use coral_format_tensor::safetensors::Safetensors;
use coral_spec::model::value::{RuleIx, TensorCodec, WordKindData};
use coral_policy_prefix_cache::{RadixCache, RadixConfig};
use coral_runtime_plugin::plugin::checkpoint::file::CheckpointFile;
use coral_runtime_plugin::plugin::open::AtDevice;
use coral_runtime_plugin::plugin::tensor::TensorData;
use coral_runtime_plugin::plugin::{NamedTensor, Request};
use coral_simulated_driver::device::{CpuKernel, DeviceMem, KernelArg, KernelTable, OutOfRange};
use coral_runtime_plugin::plugin::checkpoint::pieces::file_digest;
use coral_witness_block::session::data::deployment;
use coral_witness_block::session::kernels::origins;
use coral_witness_block::session::reached::{block_reaches, BlockGiven};

/// The word of a place that is not filled yet.
const MASK: u32 = 2;

/// The arguments of a round, as the launch passes them.
struct Args {
    weight: u64,
    prompt: u64,
    block: u64,
    /// Whether a round came before, whose block stands at `block`.
    before: bool,
}

fn args_of(a: &[KernelArg]) -> Args {
    Args {
        weight: a[0].word,
        prompt: a[1].word,
        block: a[2].word,
        before: a[4].word == 1,
    }
}

fn word(mem: &DeviceMem, at: u64) -> Result<[u8; 4], OutOfRange> {
    let b = mem.read(at, 4)?;
    Ok([b[0], b[1], b[2], b[3]])
}

/// The block that a round starts from: two masks, or that of the round before.
fn start(a: &Args, mem: &DeviceMem) -> Result<[u32; 2], OutOfRange> {
    if !a.before {
        return Ok([MASK; 2]);
    }
    Ok([
        u32::from_le_bytes(word(mem, a.block)?),
        u32::from_le_bytes(word(mem, a.block + 4)?),
    ])
}

fn put(a: &Args, mem: &mut DeviceMem, block: [u32; 2]) -> Result<(), OutOfRange> {
    mem.write(
        a.block,
        &[block[0].to_le_bytes(), block[1].to_le_bytes()].concat(),
    )
}

/// Each place's best token and its logit: the weight's three numbers of that place, each plus the
/// prompt's token. The mask is no token.
fn best(a: &Args, mem: &DeviceMem) -> Result<[(u32, f32); 2], OutOfRange> {
    let prompt = u32::from_le_bytes(word(mem, a.prompt)?) as f32;
    let logit = |i: u64| Ok(f32::from_le_bytes(word(mem, a.weight + 4 * i)?) + prompt);
    let of = |place: u64| -> Result<(u32, f32), OutOfRange> {
        let (x, y) = (logit(3 * place)?, logit(3 * place + 1)?);
        Ok(if y > x { (1, y) } else { (0, x) })
    };
    Ok([of(0)?, of(1)?])
}

/// The example's round: of the places still masked, the one with the largest logit gets its best
/// token.
fn round(
    _grid: [u32; 3],
    _block: [u32; 3],
    args: &[KernelArg],
    mem: &mut DeviceMem,
) -> Result<(), OutOfRange> {
    let a = args_of(args);
    let (mut block, best) = (start(&a, mem)?, best(&a, mem)?);
    let first = block[0] == MASK && (block[1] != MASK || best[0].1 >= best[1].1);
    let at = usize::from(!first);
    block[at] = best[at].0;
    put(&a, mem, block)
}

/// As `round`, but a place that it fills gets the other token.
fn round_other(
    grid: [u32; 3],
    size: [u32; 3],
    args: &[KernelArg],
    mem: &mut DeviceMem,
) -> Result<(), OutOfRange> {
    let a = args_of(args);
    let old = start(&a, mem)?;
    round(grid, size, args, mem)?;
    let new = start(&Args { before: true, ..a }, mem)?;
    put(
        &a,
        mem,
        [0, 1].map(|i| if new[i] == old[i] { new[i] } else { 1 - new[i] }),
    )
}

/// Fills both places in the first round, and the second round leaves them. So the last block is the
/// example's, and the first is not.
fn round_at_once(
    _: [u32; 3],
    _: [u32; 3],
    args: &[KernelArg],
    mem: &mut DeviceMem,
) -> Result<(), OutOfRange> {
    let a = args_of(args);
    let best = best(&a, mem)?;
    put(&a, mem, [best[0].0, best[1].0])
}

/// What `block_reaches` answers with this kernel and this prompt, over the CPU backend.
fn reaches(kernel: CpuKernel, prompt: u32) -> bool {
    let d = deployment();
    let digest: [u8; 32] = d.contracts[2].events[0].launches[0]
        .digest
        .as_slice()
        .try_into()
        .expect("32 bytes");
    let data: Vec<u8> = [1f32, 0.0, 0.0, 0.0, 2.0, 0.0]
        .iter()
        .flat_map(|x| x.to_le_bytes())
        .collect();
    let json = format!(
        r#"{{"w":{{"dtype":"F32","shape":[6],"data_offsets":[0,{}]}}}}"#,
        data.len()
    )
    .into_bytes();
    let header = [&(json.len() as u64).to_le_bytes()[..], &json].concat();
    let pin = file_digest(&[&header[..], &data[..]].concat());
    let Ok(file) = CheckpointFile::<Safetensors>::check(header, data, &pin) else {
        panic!("the file does not read")
    };
    let (files, pins) = (vec![file], [pin]);
    let ranges = CpuRanges {
        host_first: 32 * 256,
        host_size: 1 << 16,
        dev_first: 16 * 256,
        dev_size: 1 << 16,
    };
    let table = KernelTable::new(vec![(digest, kernel)]).expect("one kernel");
    let openers = vec![AtDevice {
        device_id: 1,
        home: 0,
        opener: CpuOpener {
            number: 0,
            table,
            ranges,
        },
    }];
    let (homes, of) = place_allocation_ranges(&d).unwrap_or_else(|e| panic!("the homes: {e:?}"));
    let options = SessionOptions {
        remembered_aux_inputs: 16,
        session: SessionNumber::next().expect("a session number"),
        codec: TensorCodec::Int(WordKindData::U32),
        max_request_tokens: 8,
        live: 1,
        queue: 4,
        sizes: PathSizes {
            homes,
            allocation_homes: of,
            limit: 1 << 20,
            tables: vec![],
            stores: (vec![], vec![]),
            depth: 1,
            side_by_side_tokens: 0,
            host_cache: None,
        },
        salt: 0,
        request_slots: 1,
        multi_gpu_limits: MultiGpuLimits {
            depth: 1,
            feed: false,
        },
        retained_steps_by_store: Vec::new(),
    };
    let Ok(cache) = RadixConfig::try_new(16, 4) else {
        panic!("the policy's sizes")
    };
    let input = NamedTensor {
        name: "prompt".into(),
        data: TensorData::of_u32s(&[prompt]),
    };
    let ask = Request {
        inputs: vec![input],
        params: vec![],
        rule: RuleIx(0),
    };
    block_reaches::<RadixCache, Safetensors, CpuBackend, CpuOpener>(
        BlockGiven {
            origins: &origins(),
            files: (files, &pins),
        },
        openers,
        cache,
        options,
        ask,
    )
}

#[test]
fn a_real_session_reaches_the_examples_state() {
    assert!(reaches(round, 1));
}

#[test]
fn a_session_with_other_blocks_is_not_the_examples() {
    assert!(!reaches(round_other, 1), "the kernel gives other tokens");
    assert!(
        !reaches(round_at_once, 1),
        "the last block is the example's, the first is not"
    );
}

/// This model gives every prompt the same two blocks, so what tells this run from the example's is
/// the prompt's own token.
#[test]
fn a_session_with_another_prompt_is_not_the_examples() {
    assert!(!reaches(round, 0), "the client sent another word");
}
