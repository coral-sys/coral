//! The gates, the norms and the sums that Qwen3.6-35B-A3B and DeepSeek-V2-Lite need beside the
//! shared contracts: what each kernel gets for 8 rows and what each result is, written by hand from
//! the kernels' sources and manifests and the models' configurations.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "test helpers fail the test loudly"
)]
use coral_kernel_h100::binaries::code;
use coral_kernel_h100::contracts::rows::{gate::*, norm_rotary::norm_rotary, recurrent_step::*};
use coral_kernel_h100::pools::STATES_113;
use coral_plan_schema::binary::Binary;
use coral_plan_schema::data::*;
use coral_plan_schema::ids::ParamIxWire;

/// What a contract gives for 8 rows.
struct Given {
    contract: ContractWire,
    /// The build of each launch, in their order.
    builds: Vec<&'static Binary>,
    /// Each operation of the graph: its name and its words.
    ops: Vec<(&'static str, Vec<Option<u64>>)>,
    /// Each buffer's number and name.
    buffers: Vec<(u64, &'static str)>,
}

macro_rules! given {
    ($contract:ident) => {
        given!($contract, 0)
    };
    ($contract:ident, $nth:literal) => {{
        let variant = $contract::variant($nth, ParamIxWire(7), 8).expect("a row");
        let build = |name: &str| {
            *code::ALL
                .iter()
                .find(|b| b.entry == name)
                .expect("a build of this name")
        };
        Given {
            contract: variant.contract().expect("its contract"),
            builds: variant
                .entries()
                .expect("its builds")
                .into_iter()
                .map(build)
                .collect(),
            ops: variant
                .ops()
                .expect("its operations")
                .into_iter()
                .map(|o| (o.1, o.2))
                .collect(),
            buffers: variant
                .buffers()
                .expect("its buffers")
                .iter()
                .map(|b| (b.0 .0, b.1))
                .collect(),
        }
    }};
}

/// A number without a live count and without a word of memory.
fn fixed(a: &AffineWire) -> i64 {
    assert!(
        a.linear.terms.is_empty() && a.linear.stride_terms.is_empty() && a.words.is_empty(),
        "{a:?}"
    );
    a.linear.constant
}

impl Given {
    fn name(&self, buffer: u64) -> &'static str {
        self.buffers
            .iter()
            .find(|b| b.0 == buffer)
            .unwrap_or_else(|| panic!("no buffer {buffer}: {:?}", self.buffers))
            .1
    }

    /// Every launch in a line: its build, its blocks, the events before it, and what is passed: a
    /// buffer by its name and the byte in it, or a number. Slots that get NULL or 0 are left out.
    fn launches(&self) -> Vec<String> {
        assert_eq!(
            self.contract.events.len(),
            self.builds.len(),
            "one launch a build"
        );
        let line = |(event, build): (&EventWire, &&Binary)| {
            let [launch] = &event.launches[..] else {
                panic!("one launch an event")
            };
            let passed = |arg: &ArgWire| match arg {
                ArgWire::Ptr { buffer, offset } => match fixed(offset) {
                    0 => Some(self.name(buffer.0).to_string()),
                    at => Some(format!("{}+{at}", self.name(buffer.0))),
                },
                ArgWire::Scalar { value, .. } => Some(fixed(value))
                    .filter(|n| *n != 0)
                    .map(|n| n.to_string()),
                ArgWire::Null => None,
            };
            let slots = build.params.iter().zip(&launch.args);
            let slots: Vec<_> = slots
                .filter_map(|(p, a)| Some(format!("{}={}", p.name, passed(a)?)))
                .collect();
            let blocks = launch.grid.iter().map(fixed).collect::<Vec<_>>();
            format!(
                "{} {blocks:?} after {:?}: {}",
                build.entry,
                event.preds,
                slots.join(" ")
            )
        };
        self.contract
            .events
            .iter()
            .zip(&self.builds)
            .map(line)
            .collect()
    }

    /// `of` as a formula: an input by its buffer and the byte in it that its first value lies at.
    fn formula(&self, of: &OperandWire) -> String {
        match of {
            OperandWire::Input(n) => {
                let [cell] = &self.contract.inputs[*n as usize].view.cells[..] else {
                    panic!("one cell a value")
                };
                match cell.offset.linear.constant {
                    0 => self.name(cell.buffer.0).to_string(),
                    at => format!("{}+{at}", self.name(cell.buffer.0)),
                }
            }
            OperandWire::Body(n) => {
                let node = &self.contract.body[*n as usize];
                let (name, words) = &self.ops[node.op as usize];
                let words: Vec<_> = words
                    .iter()
                    .map(|w| w.map_or("any".into(), |w| w.to_string()))
                    .collect();
                let args: Vec<_> = node.args.iter().map(|a| self.formula(a)).collect();
                format!(
                    "{}[{}]({})",
                    name.trim_start_matches("coral/"),
                    words.join(" "),
                    args.join(", ")
                )
            }
            OperandWire::Carry { .. } | OperandWire::Extended { .. } => panic!("{of:?}"),
        }
    }

    /// What each output becomes, by the outputs' names.
    fn values(&self) -> Vec<String> {
        let name = |o: &OutputWire| self.name(o.view.cells[0].buffer.0);
        let mut all: Vec<_> = self
            .contract
            .outputs
            .iter()
            .map(|o| format!("{} = {}", name(o), self.formula(&o.source)))
            .collect();
        all.sort();
        all
    }
}

/// The epsilon 1 / 1,000,000 as an f32's bits.
const EPS: i64 = 0x3586_37BD;

/// vLLM's gate on attention's output, a block for 1,024 values, and no scale, since the result is
/// no FP8.
#[test]
fn the_gate_of_attention_has_a_value_for_each_value() {
    let (given, width) = (given!(attention_gate), 4096);
    let sizes =
        format!("hidden={width} x_stride_t={width} gate_stride_t={width} out_stride_t={width}");
    let blocks = width / 1024;
    assert_eq!(
        given.launches(),
        [format!(
            "sigmoid_gate_mul_bf16_h{width} [8, {blocks}, 1] after []: x_ptr=x gate_ptr=gate out_ptr=y {sizes}"
        )]
    );
    assert_eq!(
        given.values(),
        [format!("y = gated-sigmoid[{width} 1 0](gate, x)")]
    );
}

/// Qwen3.6's shared experts pass one gate a row, stored in f32.
#[test]
fn the_shared_experts_are_added_with_a_gate_a_row() {
    let given = given!(shared_expert_add);
    let line = "moe_shared_gate_add_bf16_h2048 [8, 1, 1] after []: routed=plain shared=x logits=gate out=y rows=8";
    assert_eq!(given.launches(), [line]);
    assert_eq!(
        given.values(),
        ["y = add[2048 2 0](plain, gated-sigmoid[1 2048 0](gate, x))"]
    );
}

/// The end of a recurrent layer: 32 value heads of 128 a row, and a block a head. The gate rows lie
/// a whole projected row apart, 3 values for each of their own, and are cut out before the norm
/// reads them.
#[test]
fn the_norm_of_a_recurrent_layer_follows_the_cut_of_its_gates() {
    let (given, heads) = (given!(recurrent_norm), 32);
    let (width, row, all) = (heads * 128, heads * 128 * 3, 8 * heads);
    assert_eq!(
        given.launches(),
        [
            format!("gdn_row_compact_bf16_w{width}_s{row} [8, 1, 1] after []: src=gate dst=dense rows=8"),
            format!(
                "fla_gnorm_rows_bf16_v128_rpb1 [{all}, 1, 1] after [0]: X=x Y=y W=w Z=dense Rstd=roots M={all} eps={EPS}"
            ),
        ]
    );
    assert_eq!(
        given.values(),
        [format!(
            "y = gated-silu[{width} 0](gate, rms-norm[{heads} 128 1 1000000 0](x, w))"
        )]
    );
    let gate = given
        .contract
        .inputs
        .iter()
        .map(|p| &p.view.cells[0])
        .find(|c| given.name(c.buffer.0) == "gate");
    let steps = &gate.expect("the gates are read").offset.linear.terms;
    assert_eq!(
        steps[..],
        [(row * 2, VarWire::Dim(0)), (2, VarWire::Dim(2))],
        "from row to row, from value to value"
    );
}

/// The end of a recurrent layer: 32 value heads of 128 a row, and a block a head. The gate rows lie
/// a whole projected row apart, 3 values for each of their own, and the norm reads them there.
#[test]
fn the_norm_of_a_recurrent_layer_reads_its_gates_in_the_projected_row() {
    let (given, heads) = (given!(gated_norm), 32);
    let (width, row) = (heads * 128, heads * 128 * 3);
    assert_eq!(
        given.launches(),
        [format!(
            "gdn_gated_norm_v034_bf16_hv{heads}_v128_z{row}_rpb1 [8, {heads}, 1] after []: x_ptr=x z_ptr=gate w_ptr=w out_ptr=y M=8 eps={EPS}"
        )]
    );
    assert_eq!(
        given.values(),
        [format!(
            "y = gated-silu[{width} 0](gate, rms-norm[{heads} 128 1 1000000 0](x, w))"
        )]
    );
    let gate = given
        .contract
        .inputs
        .iter()
        .map(|p| &p.view.cells[0])
        .find(|c| given.name(c.buffer.0) == "gate");
    let steps = &gate.expect("the gates are read").offset.linear.terms;
    assert_eq!(
        steps[..],
        [(row * 2, VarWire::Dim(0)), (2, VarWire::Dim(2))],
        "from row to row, from value to value"
    );
}

/// The norm, the turn of the first 64 of each head's 256 values, and the gate: 16 query heads with
/// a gate each, then 2 key heads, whose values follow them in the row. The keys start after the
/// queries and their gates.
#[test]
fn the_queries_and_keys_are_normed_before_they_turn() {
    let (given, heads, keys) = (given!(norm_rotary), 16, 2);
    let (width, row, k) = (
        heads * 256,
        heads * 512 + 2 * keys * 256,
        format!("qkv+{}", heads * 512 * 2),
    );
    let pointers = format!(
        "q_gate_ptr=qkv k_ptr={k} q_out_ptr=q_out k_out_ptr=k_out gate_out_ptr=gate q_weight_ptr=w_q \
         k_weight_ptr=w_k cos_sin_cache_ptr=rope_table positions_ptr=pos"
    );
    let sizes = format!(
        "q_gate_stride_t={row} k_stride_t={row} q_out_stride_t={width} k_out_stride_t={} gate_out_stride_t={width} \
         cache_stride_p=64",
        keys * 256
    );
    let build = format!("qknr_rope_gate_bf16_qh{heads}_kvh{keys}_d256_r64");
    assert_eq!(
        given.launches(),
        [format!(
            "{build} [8, {}, 1] after []: {pointers} {sizes}",
            heads + keys
        )]
    );
    let angles = "lookup[1 262144 64](pos, rope_table)";
    let turned = |heads: u64, of: &str| {
        let normed = format!("rms-norm-plus-one[{heads} 256 1 1000000 0]({of})");
        let first = format!("slice[{heads} 256 0 64]({normed})");
        let (cos, sin) = (
            format!("repeat-slice[64 0 32 2]({angles})"),
            format!("repeat-slice[64 32 32 2]({angles})"),
        );
        let rest = format!("slice[{heads} 256 64 192]({normed})");
        format!("concat[{heads} 64 192](rotate[1 {heads} 64 0]({first}, {cos}, {sin}), {rest})")
    };
    assert_eq!(
        given.values(),
        [
            format!("gate = slice[{heads} 512 256 256](qkv)"),
            format!("k_out = {}", turned(keys, &format!("{k}, w_k"))),
            format!(
                "q_out = {}",
                turned(heads, &format!("slice[{heads} 512 0 256](qkv), w_q"))
            ),
        ]
    );
}

/// The two kernels of a recurrent layer that keep a state, each on the written row, after the
/// launch that brings the state there. A row of the projection holds the queries, the keys and the
/// values, a quarter, a quarter and a half of the channels, then `z`, as many as the values.
#[test]
fn a_recurrent_step_works_on_its_own_heads_state() {
    let (conv, delta, keys) = (given!(conv_step), given!(gated_delta_step), 16);
    let heads = 2 * keys;
    let channels = (keys + keys + heads) * 128;
    let row = channels + heads * 128;
    let made = |words: u64, parts: u64| {
        format!(
            "state_unit_init_u{words}_s{parts} [8, {parts}, 1] after []: pool=state write=to read=from has_state=has n=8"
        )
    };
    // Three inputs of 2 bytes a channel; a block of the kernel takes 256 channels.
    assert_eq!(
        conv.launches(),
        [
            made(channels * 3 / 2, channels * 3 / 2 / 1024),
            format!(
                "gdn_conv_upd_v034_bf16_cd{channels}_w4_s3_t1_x{row} [8, {}, 1] after [0]: x_ptr=x w_ptr=w \
                 conv_state_ptr=state conv_state_indices_ptr=to o_ptr=out batch=8 num_cache_lines={STATES_113} \
                 stride_x_token={channels} stride_o_token={channels}",
                channels / 256
            ),
        ]
    );
    assert_eq!(
        conv.values(),
        [
            format!("out = conv-step[{channels} 3 0](state, x, w)"),
            format!("state = conv-shift[{channels} 3](state, x)"),
        ]
    );
    // A matrix of 128 by 128 a value head. The scale is the f32 `1 / sqrt(128)`; a block takes 4 of
    // a head's 128 values.
    let scale = 0x3DB5_04F3;
    assert_eq!(
        delta.launches(),
        [
            made(heads * 128 * 128, heads * 128 * 128 / 16_384),
            format!(
                "gdn_packed_v034_bf16_h{keys}_hv{heads}_k128_x{row} [32, {}, 1] after [0]: mixed_qkv=qkv a=alpha b=beta \
                 A_log=a_log dt_bias=dt_bias o=out h0=state ht=state ssm_state_indices=to scale={scale}",
                8 * heads
            ),
        ]
    );
    let words = format!("{keys} {heads} 128 128 1 1000000");
    let kept = format!("gated-delta[{words}](state, qkv, beta, alpha, a_log, dt_bias)");
    assert_eq!(
        delta.values(),
        [
            format!("out = gated-delta-read[{words} 0]({kept}, qkv)"),
            format!("state = {kept}")
        ]
    );
    // From one row of the projection to the next, and from one row of the gates to the next: both
    // gates of every head.
    let step = |given: &Given, of: &str| {
        let cells = given.contract.inputs.iter().map(|p| &p.view.cells[0]);
        let terms = |c: &CellWire| {
            c.offset
                .linear
                .terms
                .iter()
                .find(|t| t.1 == VarWire::Dim(0))
                .map(|t| t.0)
        };
        cells
            .filter(|c| given.name(c.buffer.0) == of)
            .map(terms)
            .next()
            .flatten()
    };
    let (row, gates) = (
        i64::try_from(row).expect("a small number"),
        i64::try_from(heads).expect("a small number") * 2,
    );
    assert_eq!([step(&conv, "x"), step(&delta, "qkv")], [Some(2 * row); 2]);
    assert_eq!(
        [step(&delta, "alpha"), step(&delta, "beta")],
        [Some(2 * gates); 2]
    );
}
