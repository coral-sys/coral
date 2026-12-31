//! The served sampler: the same discrete kernel runs on every rank, on that rank's copy of its
//! inputs, and every rank stores the token it picked. There is no token copy.
//!
//! One unit: two launches with no order between them, one body node (the step's token), two
//! outputs. Rank 0's copies of the inputs are ports 0 to 2; rank 1's are their mirrors, ports 3 to
//! 5 (`Port::mirror`). What makes rank 1's token rank 0's:
//! - the logits: both ranks' rows store the one value `n_logits()` (the all-gather and the permutes
//!   establish it);
//! - the sampler's words and position: both ranks' tables store the one value of `n_words()` and
//!   `n_pos()`. The host writes both tables; that it writes the same ones on both ranks is an
//!   obligation of the engine;
//! - the kernel: equal input bytes give equal tokens. That is part of this contract, which is
//!   trusted, and tested by a run that compares the ranks.
//!
//! The rows are the served kernel's (`sample_bf16`): logits `[rows][vocab]`, two bytes an element;
//! words `[rows][7]`, `u32` (temperature, top-k, top-p, min-p, stream low, stream high, seeded
//! flag); position `[rows]`, `i64`; token `[rows]`, `i64`.
use crate::head_model::*;
use crate::head_units::*;
use crate::local::*;
use crate::model::*;
use crate::token::*;
use crate::tile::*;
use crate::units::*;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::kernel_contract::*;
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use crate::terms::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The nodes
/// The sampler's seven words of a step: a client input.
pub open spec fn n_words() -> GraphNodeId {
    nid(7, 0)
}

/// The step's position in its random stream: a client input.
pub open spec fn n_pos() -> GraphNodeId {
    nid(8, 0)
}

pub open spec fn op_words() -> OpId {
    OpId(19)
}

pub open spec fn op_pos() -> OpId {
    OpId(20)
}

/// The token of a step reads its logits, its words and its position.
pub open spec fn token_node() -> GraphNode {
    node(op_sample(), seq![cur(n_logits()), cur(n_words()), cur(n_pos())])
}

// ---------------------------------------------------------------- The codecs
/// The codec of each table: the logits' floating-point format, and the two integer formats.
pub struct SampleCodecs {
    pub real: CodecId,
    pub word: CodecId,
    pub long: CodecId,
}

/// `c` decodes one cell to the integer it holds in format `k`, as a real number. An integer never
/// decodes `NonFinite`.
pub open spec fn decodes_int(cx: CodecEnv, c: CodecId, k: WordKind) -> bool {
    forall|bs: Seq<Seq<u8>>|
        #![trigger (cx.decode)(c, 0, bs)]
        bs.len() == 1 && bs[0].len() == word_width(k) ==> (cx.decode)(c, 0, bs) == Scalar::Finite(
            decode_word(k, bs[0]) as real,
        )
}

/// The deployment's codecs: the floating-point format's id, then the two integer formats' ids.
pub open spec fn sample_codecs(codec: CodecId) -> SampleCodecs {
    SampleCodecs { real: codec, word: CodecId(codec.0 + 1), long: CodecId(codec.0 + 2) }
}

pub open spec fn sample_codecs_ok(cx: CodecEnv, c: SampleCodecs) -> bool {
    &&& decodes_int(cx, c.word, WordKind::U32)
    &&& decodes_int(cx, c.long, WordKind::I64)
}

// ---------------------------------------------------------------- Memory
/// The sampler's words a row.
pub open spec fn words() -> nat {
    7
}

pub open spec fn b_words(q: nat) -> BufferId {
    BufferId(44 + q)
}

pub open spec fn b_pos(q: nat) -> BufferId {
    BufferId(46 + q)
}

/// Element `pt[2]` of row `pt[0]` of a packed table with `n` elements of `width` bytes a row.
pub open spec fn table_cell(b: BufferId, width: nat, n: nat) -> Cell {
    Cell {
        buffer: b,
        offset: aff(lin(0, seq![(width as int, dim(2)), ((width * n) as int, dim(0))]), seq![]),
        dtype: DType { width },
    }
}

/// A packed table: one row an item, one member, `n` elements of `width` bytes. Opaque:
/// `lemma_table_view` states its fields.
#[verifier::opaque]
pub open spec fn table_view(b: BufferId, width: nat, n: nat, codec: CodecId) -> View {
    View {
        rank: 3,
        bounds: seq![param(p_b()), lin(1, seq![]), lin(n as int, seq![])],
        guards: seq![],
        cells: seq![table_cell(b, width, n)],
        write_units: seq![table_cell(b, width, n)],
        codec,
        lane: lin(0, seq![]),
    }
}

pub proof fn lemma_table_view(b: BufferId, width: nat, n: nat, codec: CodecId)
    ensures
        table_view(b, width, n, codec).rank == 3,
        table_view(b, width, n, codec).bounds.len() == 3,
        table_view(b, width, n, codec).bounds[0] == param(p_b()),
        table_view(b, width, n, codec).bounds[1] == lin(1, seq![]),
        table_view(b, width, n, codec).bounds[2] == lin(n as int, seq![]),
        table_view(b, width, n, codec).guards.len() == 0,
        table_view(b, width, n, codec).cells.len() == 1,
        table_view(b, width, n, codec).cells[0] == table_cell(b, width, n),
        table_view(b, width, n, codec).write_units.len() == 1,
        table_view(b, width, n, codec).write_units[0] == table_cell(b, width, n),
        table_view(b, width, n, codec).codec == codec,
        table_view(b, width, n, codec).lane == lin(0, seq![]),
{
    reveal(table_view);
}

/// Rank `q`'s words, position and token tables.
pub open spec fn words_view(q: nat, c: SampleCodecs) -> View {
    table_view(b_words(q), 4, words(), c.word)
}

pub open spec fn pos_view(q: nat, c: SampleCodecs) -> View {
    table_view(b_pos(q), 8, 1, c.long)
}

pub open spec fn token_view(q: nat, c: SampleCodecs) -> View {
    table_view(b_token(q), 8, 1, c.long)
}

// ---------------------------------------------------------------- The contract
/// Rank `q`'s positions are not negative: the word at row `i` of its position table, for every row
/// the launch runs. The host writes the table, and whoever submits the launch shows it.
pub open spec fn pos_word(q: nat) -> Word {
    Word { buffer: b_pos(q), index: lin(0, seq![(1int, dim(0))]), kind: WordKind::I64 }
}

pub open spec fn pos_fact(q: nat) -> MemAssert {
    MemAssert::AllHold {
        rank: 1,
        bounds: seq![param(p_b())],
        guards: seq![],
        conclusion: aff(lin(0, seq![]), seq![(1int, pos_word(q))]),
    }
}

/// Rank `q`'s launch: it reads that rank's three tables and writes that rank's tokens.
pub open spec fn sampler_event(q: nat, c: SampleCodecs) -> AtomicEvent {
    AtomicEvent {
        launches: seq![rank_launch(8, q, seq![b_logits(q), b_words(q), b_pos(q), b_token(q)])],
        preds: seq![],
        reads: seq![tile_view(t_logits(q), c.real), words_view(q, c), pos_view(q, c)],
        writes: seq![token_view(q, c)],
        int_pre: seq![pos_fact(q)],
        int_post: seq![],
    }
}

/// The replicated sampler. Opaque: `lemma_sampler_contract` states its fields.
#[verifier::opaque]
pub open spec fn sampler_contract(c: SampleCodecs) -> KernelContract {
    KernelContract {
        events: seq![sampler_event(0, c), sampler_event(1, c)],
        items: aff(param(p_b()), seq![]),
        inputs: seq![
            port(tile_view(t_logits(0), c.real), one_member()),
            port(words_view(0, c), one_member()),
            port(pos_view(0, c), one_member()),
            mirror_port(tile_view(t_logits(1), c.real), one_member(), 0),
            mirror_port(words_view(1, c), one_member(), 1),
            mirror_port(pos_view(1, c), one_member(), 2),
        ],
        body: seq![
            BodyNode {
                op: op_sample(),
                args: seq![Operand::Input(0), Operand::Input(1), Operand::Input(2)],
                len: one_member(),
            },
        ],
        outputs: seq![
            out(token_view(0, c), Operand::Body(0)),
            out(token_view(1, c), Operand::Body(0)),
        ],
    }
}

pub proof fn lemma_sampler_contract(c: SampleCodecs)
    ensures
        sampler_contract(c).events == seq![sampler_event(0, c), sampler_event(1, c)],
        sampler_contract(c).items == aff(param(p_b()), seq![]),
        sampler_contract(c).inputs.len() == 6,
        sampler_contract(c).inputs[0] == port(tile_view(t_logits(0), c.real), one_member()),
        sampler_contract(c).inputs[1] == port(words_view(0, c), one_member()),
        sampler_contract(c).inputs[2] == port(pos_view(0, c), one_member()),
        sampler_contract(c).inputs[3] == mirror_port(
            tile_view(t_logits(1), c.real),
            one_member(),
            0,
        ),
        sampler_contract(c).inputs[4] == mirror_port(words_view(1, c), one_member(), 1),
        sampler_contract(c).inputs[5] == mirror_port(pos_view(1, c), one_member(), 2),
        sampler_contract(c).body.len() == 1,
        sampler_contract(c).body[0].op == op_sample(),
        sampler_contract(c).body[0].args == seq![
            Operand::Input(0),
            Operand::Input(1),
            Operand::Input(2),
        ],
        sampler_contract(c).body[0].len == one_member(),
        sampler_contract(c).outputs.len() == 2,
        sampler_contract(c).outputs[0] == out(token_view(0, c), Operand::Body(0)),
        sampler_contract(c).outputs[1] == out(token_view(1, c), Operand::Body(0)),
{
    reveal(sampler_contract);
}

/// Both ranks' copies name one value each, and both ranks' tokens are the step's. Opaque:
/// `lemma_sampler_binding`.
#[verifier::opaque]
pub open spec fn sampler_binding() -> Binding {
    let ins = seq![item_target(n_logits()), item_target(n_words()), item_target(n_pos())];
    Binding {
        body_nodes: seq![n_token()],
        item_group: item_target(n_token()).group,
        item_index: item_target(n_token()).index,
        inputs: ins + ins,
        outputs: seq![item_target(n_token()), item_target(n_token())],
    }
}

pub proof fn lemma_sampler_binding()
    ensures
        sampler_binding().body_nodes == seq![n_token()],
        sampler_binding().item_group == item_target(n_token()).group,
        sampler_binding().item_index == item_target(n_token()).index,
        sampler_binding().inputs.len() == 6,
        sampler_binding().inputs[0] == item_target(n_logits()) && sampler_binding().inputs[3]
            == item_target(n_logits()),
        sampler_binding().inputs[1] == item_target(n_words()) && sampler_binding().inputs[4]
            == item_target(n_words()),
        sampler_binding().inputs[2] == item_target(n_pos()) && sampler_binding().inputs[5]
            == item_target(n_pos()),
        sampler_binding().outputs == seq![item_target(n_token()), item_target(n_token())],
{
    reveal(sampler_binding);
}

} // verus!
