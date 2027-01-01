//! **An example of a record with pieces that meets every condition of
//! `pieces::lemma_piece_names_step`**: a batch of two requests with three batch tokens each.
//! Request 0 has steps 1 and 2 from before the record and runs 3, 4 and 5. Request 1 has none and
//! runs 6, 7 and 8. So the starts are 0, 3 and 6, and the words `has` are 1 and 0. At batch tokens
//! 0, 1 and 2 the port has step 2, and at 3, 4 and 5 it has none.
//!
//! One unit has the port and copies what it reads. It meets **everything that the windows' proof
//! asks of a unit** (`windows::unit_given`), including the kind of its record. So no condition
//! there excludes such a port.
//!
//! The words are in one block of i32 words: the starts, then `from`, `to` and `has` of the two
//! requests. The step graph is any graph in which the edge between records is the input edge, as
//! verified startup requires.
#[cfg(verus_keep_ghost)]
use super::{
    previous_steps::{previous_step_ports_held, carries_chain},
    edges::{session_edges, unit_reads},
    feeds::feeds_held,
    groups_held::groups_held,
    items::{items_ok, lemma_batch_token_items, lemma_var, olds_counted},
    pieces::{
        lemma_piece_names_step, lemma_piece_starts, lemma_pieces_held, of_piece, piece_at,
        piece_form, piece_words, pieces_held, pieces_there, PieceTables,
    },
    pins::{
        from_start, lemma_batch_token_pin, lemma_word_at_pinned_request, pin_form, to_end,
        word_at_pinned_request,
    },
    plan_takes::{items_fit, ports_fit, ports_named},
    windows::{
        lemma_token_at, members_counted, pins_held, batched_request_pinned, unit_checked,
        unit_given, NamedUnit, InvocationWithGraph,
    },
    *,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::{
    batch::{BatchEntry, OutputSteps},
    frame_names::kind::InvocationKind,
    staged_facts::{
        page_words::{lemma_table_words, table_word, table_words},
        record_cells::CellTables,
        record_states::{
            cuts_say, reads_say, room, starts_say, state_read_at, store_words_at, unit_at,
            units_say, units_listed, writes_say, RequestStateRead, StoreTableSet, SpecUnitWords,
            UnitTableWords,
        },
    },
    store_driver::has_words_match_batch,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{lemma_chain_first, lemma_chain_parent};
#[cfg(verus_keep_ghost)]
use coral_plan_units::carry_forms::carries_ok;
#[cfg(verus_keep_ghost)]
use coral_plan_units::key_ranges::{range_items, range_port, ranges_live};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::ParamRange;
#[cfg(verus_keep_ghost)]
use super::{in_frame, items::per_gpu_counts_agree, plan_takes::ranges_fit};
#[cfg(verus_keep_ghost)]
use coral_plan_units::{
    bind_graph::graph_ok, bindings::shape_ok, paged_read::TableAt, window_read::last_members,
};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::CodecId;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{GraphNodeId, StageId, Step};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::WordKindData;
#[cfg(verus_keep_ghost)]
use coral_plan_units::key_forms::lemma_old_key;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- The batch and the run's steps
/// Request 0: steps 3, 4 and 5 of a request that ran 1 and 2 before.
spec fn older(e: BatchEntry) -> bool {
    e.first == 3 && e.count == 3 && e.old == 2 && e.gives == (OutputSteps { first: 0, count: 0 })
        && e.chain@ == seq![StepId(1), StepId(2), StepId(3), StepId(4), StepId(5)]
}

/// Request 1: steps 6, 7 and 8, the first of the request.
spec fn fresh(e: BatchEntry) -> bool {
    e.first == 6 && e.count == 3 && e.old == 0 && e.gives == (OutputSteps { first: 0, count: 0 })
        && e.chain@ == seq![StepId(6), StepId(7), StepId(8)]
}

/// The batch of the two requests.
spec fn two_rows(bt: Batch) -> bool {
    bt.requests@.len() == 2 && older(bt.requests@[0]) && fresh(bt.requests@[1])
}

/// Step `i` continues from step `i - 1` along `e`, except for the load step 0 and the first step of
/// each request.
spec fn steps_along(e: EdgeId) -> StepGraph {
    StepGraph {
        steps: Seq::new(
            9,
            |i: int|
                Step {
                    stage: StageId(0),
                    parents: IMap::new(
                        |x: EdgeId| x == e && i > 1 && i != 6,
                        |x: EdgeId| StepId((i - 1) as nat),
                    ),
                    last: StepId(i as nat),
                },
        ),
        group: e,
    }
}

/// The chains of the two requests are those of the graph.
proof fn lemma_example_chains(g: StepSchema, bt: Batch)
    requires
        two_rows(bt),
        carries_chain(g),
    ensures
        bt.wf(),
        batched_requests_in_step_graph(
            steps_along(session_edges(g).back),
            g,
            SubmittedAs::Tokens(bt),
        ),
        bt.den().len() == 2 && first_token_index(bt.den(), 0) == 0 && first_token_index(bt.den(), 1)
            == 3 && first_token_index(bt.den(), 2) == 6,
{
    let e = session_edges(g).back;
    let d = steps_along(e);
    bt.lemma_batch();
    let b = bt.den();
    let (e0, e1) = (bt.requests@[0], bt.requests@[1]);
    assert(b[0].chain == e0.chain@ && b[1].chain == e1.chain@);
    assert(b[0].count == 3 && b[1].count == 3 && b[0].first == 3 && b[1].first == 6);
    reveal_with_fuel(first_token_index, 3);
    assert(bt.wf()) by {
        reveal(Batch::wf);
        reveal(BatchEntry::wf);
        reveal(BatchedRequest::wf);
        e0.lemma_den();
        e1.lemma_den();
        e0.lemma_gives();
        e1.lemma_gives();
        assert(e0.wf() && e1.wf());
    }
    let none = Seq::<StepId>::empty();
    lemma_chain_first(d, StepId(1), e);
    lemma_chain_parent(d, StepId(2), e, StepId(1), none.push(StepId(1)));
    lemma_chain_parent(d, StepId(3), e, StepId(2), none.push(StepId(1)).push(StepId(2)));
    lemma_chain_parent(
        d,
        StepId(4),
        e,
        StepId(3),
        none.push(StepId(1)).push(StepId(2)).push(StepId(3)),
    );
    lemma_chain_parent(
        d,
        StepId(5),
        e,
        StepId(4),
        none.push(StepId(1)).push(StepId(2)).push(StepId(3)).push(StepId(4)),
    );
    assert(b[0].chain =~= none.push(StepId(1)).push(StepId(2)).push(StepId(3)).push(StepId(4)).push(
        StepId(5),
    ));
    lemma_chain_first(d, StepId(6), e);
    lemma_chain_parent(d, StepId(7), e, StepId(6), none.push(StepId(6)));
    lemma_chain_parent(d, StepId(8), e, StepId(7), none.push(StepId(6)).push(StepId(7)));
    assert(b[1].chain =~= none.push(StepId(6)).push(StepId(7)).push(StepId(8)));
    lemma_batched_requests_lines(d, g, SubmittedAs::Tokens(bt));
}

// ---------------------------------------------------------------- The words
/// The words of the block: the starts, `from`, `to`, `has`.
// verus-lint: allow(bytes): nine words of an example
spec fn block() -> Seq<u8> {
    seq![0, 3, 6, 0, 0, 0, 1, 1, 0]
}

/// The block at address 0 of GPU 1. Each word has four bytes, the lowest first.
// verus-lint: allow(bytes): nine words of an example
spec fn block_there() -> Mem {
    Mem {
        bytes: IMap::new(
            |x: Addr| x.device == DeviceId(1) && 0 <= x.offset < 36,
            |x: Addr|
                if x.offset % 4 == 0 {
                    block()[x.offset / 4]
                } else {
                    0u8
                },
        ),
    }
}

/// The table that starts at word `at` of the block.
spec fn table(at: i64) -> TableAt {
    TableAt { buf: 0, at }
}

/// The first byte of word `k` of the block.
spec fn byte_of(k: int) -> Addr {
    Addr { device: DeviceId(1), offset: 4 * k }
}

/// The four bytes of word `k`: its value, and three zeros.
proof fn lemma_block_bytes(k: int)
    requires
        0 <= k < 9,
    ensures
        read_bytes(block_there(), byte_of(k), 4) matches Some(bs) && bs[0] == block()[k] && bs[1]
            == 0 && bs[2] == 0 && bs[3] == 0,
{
    assert forall|j: int| 0 <= j < 4 implies block_there().bytes.contains_key(
        #[trigger] addr_plus(byte_of(k), j),
    ) && block_there().bytes[addr_plus(byte_of(k), j)] == if j == 0 {
        block()[k]
    } else {
        0u8
    } by {
        assert((4 * k + j) % 4 == j && (4 * k + j) / 4 == k);
    }
}

/// Word `k` of buffer 0 begins at `byte_of(k)`.
proof fn lemma_block_place(args: Args, k: int)
    requires
        block_at(args),
    ensures
        word_addr(
            args,
            Seq::empty(),
            Word {
                buffer: BufferId(0),
                index: Linear { constant: k, terms: Seq::empty(), stride_terms: Seq::empty() },
                kind: WordKindData::I32.den(),
            },
        ) == Some(byte_of(k)),
{
    reveal_with_fuel(sum_terms, 1);
    reveal_with_fuel(sum_strides, 1);
}

/// The value of word `i` of the table that starts at word `at` of the block. Its address and its
/// bytes have a lemma each.
proof fn lemma_block_word(args: Args, at: i64, i: int)
    requires
        block_at(args),
        0 <= at + i < 9,
    ensures
        table_word(block_there(), args, table(at), WordKindData::I32, i) == Some(
            block()[at + i] as int,
        ),
{
    lemma_block_place(args, at + i);
    lemma_block_bytes(at + i);
}

/// The tables that the port reads, and the words that the store gave: request 0 starts from unit 0
/// and leaves its state there; request 1 has unit 1 and starts from nothing.
spec fn tables() -> PieceTables {
    let at = table(0);
    PieceTables {
        cell_tables: CellTables {
            starts: at,
            lens: at,
            slots: at,
            kind: WordKindData::I32,
            slot_kind: WordKindData::I32,
            requests: 2,
            tokens: 6,
            cells: 1,
            window: None,
        },
        recurrent_state: StoreTableSet {
            from: table(3),
            to: table(5),
            has: table(7),
            cell: None,
            kind: WordKindData::I32,
            has_kind: WordKindData::I32,
            requests: 2,
            keeps: 1,
            cut: None,
        },
        words: SpecUnitWords {
            reads: seq![
                RequestStateRead { from: 0, cell: 0, has: true },
                RequestStateRead { from: 0, cell: 0, has: false },
            ],
            writes: seq![0usize, 1usize],
            cuts: Seq::empty(),
        },
    }
}

/// The arguments place buffer 0 at the address of the block.
spec fn block_at(args: Args) -> bool {
    args.base.contains_key(BufferId(0)) && args.base[BufferId(0)] == (Addr {
        device: DeviceId(1),
        offset: 0,
    })
}

/// The words of the store's tables and of the starts in the block, as numbers.
spec fn example_words() -> UnitTableWords {
    UnitTableWords {
        from: seq![0int, 0int],
        cell: None,
        has: seq![1int, 0int],
        to: seq![0int, 1int],
        cut: None,
        starts: Some(seq![0int, 3int, 6int]),
    }
}

/// The two words of the table at word `at` of the block.
proof fn lemma_example_pair(args: Args, at: i64, w: Seq<int>)
    requires
        block_at(args),
        0 <= at <= 7 && w.len() == 2 && w[0] == block()[at as int] as int && w[1] == block()[at
            + 1] as int,
    ensures
        table_words(block_there(), args, table(at), WordKindData::I32, 2) == Some(w),
{
    hide(table_word);
    lemma_block_word(args, at, 0);
    lemma_block_word(args, at, 1);
    assert forall|i: int| 0 <= i < w.len() implies #[trigger] table_word(
        block_there(),
        args,
        table(at),
        WordKindData::I32,
        i,
    ) == Some(w[i]) by {
        assert(i == 0 || i == 1);
    }
    lemma_table_words(block_there(), args, table(at), WordKindData::I32, w);
}

/// The block has the words `example_words` at the store's tables and the starts.
proof fn lemma_example_words_at(args: Args)
    requires
        block_at(args),
    ensures
        store_words_at(
            block_there(),
            args,
            tables().recurrent_state,
            Some((tables().cell_tables.starts, tables().cell_tables.kind)),
        ) == Some(example_words()),
{
    hide(table_word);
    let (t, x) = (tables().recurrent_state, example_words());
    assert(t.requests * t.keeps == 2) by {
        vstd::arithmetic::mul::lemma_mul_basics(t.requests as int);
    }
    lemma_example_pair(args, 3, x.from);
    lemma_example_pair(args, 5, x.to);
    lemma_example_pair(args, 7, x.has);
    let s = x.starts->0;
    lemma_block_word(args, 0, 0);
    lemma_block_word(args, 0, 1);
    lemma_block_word(args, 0, 2);
    assert forall|i: int| 0 <= i < s.len() implies #[trigger] table_word(
        block_there(),
        args,
        table(0),
        WordKindData::I32,
        i,
    ) == Some(s[i]) by {
        assert(i == 0 || i == 1 || i == 2);
    }
    lemma_table_words(block_there(), args, table(0), WordKindData::I32, s);
    reveal(store_words_at);
}

/// The store's words and the batch's starts are in the block, and `has` says which request has an
/// older step.
proof fn lemma_example_state(args: Args, g: StepSchema, bt: Batch)
    requires
        block_at(args),
        two_rows(bt) && carries_chain(g),
    ensures
        units_say(
            store_words_at(
                block_there(),
                args,
                tables().recurrent_state,
                Some((tables().cell_tables.starts, tables().cell_tables.kind)),
            ),
            tables().words,
            bt.den(),
            room(tables().recurrent_state),
        ) && has_words_match_batch(tables().words.reads, bt.den()),
{
    let (f, b, x) = (tables(), bt.den(), example_words());
    bt.lemma_batch();
    lemma_example_chains(g, bt);
    lemma_example_words_at(args);
    vstd::arithmetic::mul::lemma_mul_basics(2);
    assert(reads_say(x, f.words.reads, 2)) by {
        reveal(reads_say);
        assert forall|r: int| 0 <= r < 2 implies {
            let y = #[trigger] state_read_at(f.words.reads, r);
            &&& x.from[r] == y.0 && x.has[r] == y.2
            &&& match x.cell {
                Some(c) => c[r] == y.1,
                None => y.1 == 0,
            }
        } by {
            assert(r == 0 || r == 1);
        }
    }
    assert(writes_say(x, f.words.writes, (2, 1))) by {
        reveal(writes_say);
        reveal(units_listed);
        assert forall|i: int| 0 <= i < 2 * 1 implies #[trigger] x.to[i] == unit_at(
            f.words.writes,
            i,
        ) by {
            assert(i == 0 || i == 1);
        }
    }
    assert(cuts_say(x.cut, f.words.cuts, 2)) by {
        reveal(cuts_say);
    }
    assert(starts_say(x.starts->0, b, 2)) by {
        reveal(starts_say);
        assert forall|r: int| 0 <= r <= 2 implies #[trigger] (x.starts->0)[r] == first_token_index(
            b,
            if r < b.len() {
                r
            } else {
                b.len() as int
            },
        ) by {
            assert(r == 0 || r == 1 || r == 2);
        }
    }
    reveal(units_say);
    assert(b[0].chain.len() == 5 && b[0].count == 3 && b[1].chain.len() == 3 && b[1].count == 3);
    reveal(has_words_match_batch);
}

/// The block has the batch's words.
proof fn lemma_example_words(args: Args, g: StepSchema, bt: Batch)
    requires
        block_at(args),
        two_rows(bt) && carries_chain(g),
    ensures
        piece_words(block_there(), args, tables(), bt.den()),
{
    lemma_example_state(args, g, bt);
    reveal(piece_words);
}

// ---------------------------------------------------------------- The port
/// The pin of the port: the batch token's own request, one of two.
spec fn own_row() -> Pin {
    Pin {
        guards: seq![from_start(tables().cell_tables), to_end(tables().cell_tables)],
        count: Linear { constant: 2, terms: Seq::empty(), stride_terms: Seq::empty() },
    }
}

/// The view of a value of one element at each batch token, as many as the plan's parameter says.
spec fn one_each(n: KeyParts) -> coral_spec::execution::memory::View {
    let one = Linear { constant: 1, terms: Seq::empty(), stride_terms: Seq::empty() };
    coral_spec::execution::memory::View {
        rank: 3,
        bounds: seq![rows_term(n).linear, one, one],
        guards: Seq::empty(),
        cells: Seq::empty(),
        write_units: Seq::empty(),
        codec: CodecId(0),
        lane: Linear { constant: 0, ..one },
    }
}

/// The parameter for the number of batch tokens.
spec fn rows_term(n: KeyParts) -> Affine {
    Affine {
        linear: Linear {
            constant: 0,
            terms: seq![(1int, Var::Param(ParamId(n.token_count_param as nat)))],
            stride_terms: Seq::empty(),
        },
        words: Seq::empty(),
    }
}

/// The constant `c` as a term.
spec fn number(c: int) -> Affine {
    Affine {
        linear: Linear { constant: c, terms: Seq::empty(), stride_terms: Seq::empty() },
        words: Seq::empty(),
    }
}

/// The contract: one port with the step before the piece, whose value is copied.
spec fn copies(n: KeyParts) -> KernelContract {
    let port = Port {
        view: one_each(n),
        members: word_at_pinned_request(
            tables().recurrent_state.has,
            tables().recurrent_state.has_kind,
        ),
        zero: Seq::empty(),
        mirror: None,
        pin: pinned(own_row()),
    };
    KernelContract {
        events: Seq::empty(),
        items: rows_term(n),
        inputs: seq![port],
        body: Seq::empty(),
        outputs: seq![out(one_each(n), Operand::Input(0))],
    }
}

/// Its binding: the items are the batch tokens, and the port and its copy have the value `v` of the
/// step before the piece.
spec fn copies_to(v: GraphNodeId) -> Binding {
    let t = TargetName {
        node: v,
        group: number(-3),
        index: word_at_pinned_request(tables().cell_tables.starts, tables().cell_tables.kind),
        element: elem_affine(),
        pin: pinned(own_row()),
    };
    let row = Affine {
        linear: Linear {
            constant: 0,
            terms: seq![(1int, Var::Dim(DimId(0)))],
            stride_terms: Seq::empty(),
        },
        words: Seq::empty(),
    };
    Binding {
        body_nodes: Seq::empty(),
        item_group: number(-2),
        item_index: row,
        inputs: seq![t],
        outputs: seq![t],
    }
}

/// The one port of `x` has the key and the count of the step before a piece, over the example's
/// tables, in a record of the batch, whose batch tokens are the items.
spec fn example(x: NamedUnit, n: KeyParts, g: StepSchema, bt: Batch) -> bool {
    &&& two_rows(bt) && carries_chain(g)
    &&& x.contract == copies(n) && x.binding == copies_to(x.binding.inputs[0].node)
    &&& x.args.ints.contains_key(ParamId(n.token_count_param as nat)) && x.args.ints[ParamId(
        n.token_count_param as nat,
    )] == 6
    &&& x.world.step_graph == steps_along(session_edges(g).back) && x.names == frame_names(
        bt.den(),
        StepId(0),
    )
    &&& x.memory == block_there() && block_at(x.args)
}

/// The names of the example name the steps before by its graph.
proof fn lemma_example_backs(g: StepSchema, bt: Batch)
    requires
        two_rows(bt) && carries_chain(g),
    ensures
        super::step_across::backs_named(
            frame_names(bt.den(), StepId(0)),
            steps_along(session_edges(g).back),
            session_edges(g).back,
            batch_steps(bt.den(), bt.den().len() as int),
        ),
{
    let b = bt.den();
    lemma_example_chains(g, bt);
    lemma_batch_len(b, 2);
    bt.lemma_batch();
    let steps = batch_steps(b, 2);
    assert forall|t: int| 0 <= t < steps.len() implies (#[trigger] steps[t]).0 < 9 by {
        let (s, i) = lemma_token_at(b, 2, t);
        assert(b[s].wf());
        super::step_across::lemma_own_step(b, s, i);
        assert(b[s].chain == bt.requests@[s].chain@);
    }
    super::step_across::lemma_chain_named(bt, steps_along(session_edges(g).back), g, steps);
}

/// The conditions of `lemma_piece_names_step` that do not depend on the batch token.
proof fn lemma_example_given(x: NamedUnit, n: KeyParts, g: StepSchema, bt: Batch)
    requires
        example(x, n, g, bt),
    ensures
        bt.wf() && rows_named(x.names, bt.den()) && batched_requests_in_step_graph(
            x.world.step_graph,
            g,
            SubmittedAs::Tokens(bt),
        ),
        carries_chain(g) && of_piece(x, 0) && super::step_across::backs_named(
            x.names,
            x.world.step_graph,
            session_edges(g).back,
            batch_steps(bt.den(), bt.den().len() as int),
        ),
        piece_form(x, 0, tables(), bt.requests@.len() as int) && piece_words(
            x.memory,
            x.args,
            tables(),
            bt.den(),
        ),
{
    lemma_example_chains(g, bt);
    lemma_example_words(x.args, g, bt);
    lemma_pinned(own_row());
    lemma_own_row(x.args);
    assert(piece_form(x, 0, tables(), 2)) by {
        reveal(piece_form);
    }
    assert(rows_named(x.names, bt.den())) by {
        reveal(rows_named);
    }
    lemma_example_backs(g, bt);
}

/// `piece_at` holds at batch token `at.1` of the piece of request `at.0`.
proof fn lemma_example_at(x: NamedUnit, n: KeyParts, g: StepSchema, bt: Batch, at: (int, int))
    requires
        example(x, n, g, bt),
        0 <= at.0 < bt.den().len() && 0 <= at.1 < bt.den()[at.0].count,
    ensures
        piece_at(x, g, bt.den(), 0, at.0, at.1),
{
    lemma_example_given(x, n, g, bt);
    lemma_piece_names_step(x, g, bt, 0, tables(), at);
}

/// Request `s` of the batch has three steps from batch token `3 * s` on, and two older steps before
/// them if `s` is 0.
proof fn lemma_example_line(g: StepSchema, bt: Batch, s: int)
    requires
        two_rows(bt) && carries_chain(g),
        0 <= s < 2,
    ensures
        bt.den().len() == 2 && first_token_index(bt.den(), s) == 3 * s && bt.den()[s].count == 3
            && bt.den()[s].chain.len() == if s == 0 {
            5int
        } else {
            3
        },
        s == 0 ==> bt.den()[0].wf() && bt.den()[0].chain[1] == StepId(2),
{
    lemma_example_chains(g, bt);
    bt.lemma_batch();
    assert(s == 0 || s == 1);
    assert(bt.den()[s].chain == bt.requests@[s].chain@);
}

/// **The port has step 2 at each batch token of the first piece** (`s` is 0) **and no member at
/// those of the second.**
proof fn lemma_example(x: NamedUnit, n: KeyParts, g: StepSchema, bt: Batch, s: int, i: int)
    requires
        example(x, n, g, bt),
        0 <= s < 2 && 0 <= i < 3,
    ensures
        member_count(x.memory, x.args, x.contract.inputs[0], 3 * s + i) == if s == 0 {
            1int
        } else {
            0
        },
        s == 0 ==> member_id(x.memory, x.args, x.names, x.binding.inputs[0], i, 0) == Some(
            ValueId { step: StepId(2), node: x.binding.inputs[0].node },
        ),
{
    let b = bt.den();
    lemma_example_line(g, bt, s);
    lemma_example_at(x, n, g, bt, (s, i));
    reveal(piece_at);
    if s == 0 {
        lemma_back_name(b, StepId(0), 0, 0);
    }
}

/// The unit's items are the six batch tokens.
proof fn lemma_example_six(x: NamedUnit, n: KeyParts, g: StepSchema, bt: Batch)
    requires
        example(x, n, g, bt),
    ensures
        x.items() == 6,
{
    lemma_var(
        x.memory,
        x.args,
        Seq::empty(),
        x.contract.items,
        Var::Param(ParamId(n.token_count_param as nat)),
    );
}

/// The port's pin at batch token `at.1` of the piece of request `at.0`.
proof fn lemma_example_pin(x: NamedUnit, n: KeyParts, g: StepSchema, bt: Batch, at: (int, int))
    requires
        example(x, n, g, bt),
        0 <= at.0 < bt.den().len() && 0 <= at.1 < bt.den()[at.0].count,
    ensures
        batched_request_pinned(x, bt.den(), 0, at.0, at.1),
{
    lemma_pinned(own_row());
    assert(of_piece(x, 0));
    lemma_example_at(x, n, g, bt, at);
    reveal(piece_at);
}

/// **The conditions of the windows' proof on a unit's pinned ports hold together.**
proof fn lemma_example_held(x: NamedUnit, n: KeyParts, g: StepSchema, bt: Batch)
    requires
        example(x, n, g, bt),
    ensures
        pins_held(x, SubmittedAs::Tokens(bt)) && pieces_held(x, g, SubmittedAs::Tokens(bt)),
{
    let b = bt.den();
    assert(x.contract.inputs.len() == 1 && x.binding.inputs.len() == 1);
    lemma_example_given(x, n, g, bt);
    assert(pieces_there(x, bt)) by {
        reveal(pieces_there);
        assert(piece_form(x, 0, tables(), bt.requests@.len() as int) && piece_words(
            x.memory,
            x.args,
            tables(),
            b,
        ));
    }
    lemma_pieces_held(x, g, bt);
    reveal(pins_held);
    assert forall|p: int, s: int, i: int|
        0 <= p < x.contract.inputs.len() && 0 <= s < b.len() && 0 <= i
            < b[s].count implies #[trigger] batched_request_pinned(x, b, p, s, i) by {
        lemma_example_pin(x, n, g, bt, (s, i));
    }
}

/// What the plan's check finds of the unit alone: its form, its keys, and that it has no operand.
proof fn lemma_example_checked(x: NamedUnit, n: KeyParts, g: StepSchema, bt: Batch)
    requires
        example(x, n, g, bt),
    ensures
        unit_checked(x, n),
        unit_reads(
            x.world.operator_graph.nodes,
            session_edges(g),
            x.contract,
            x.binding,
            InvocationKind::Tokens,
        ),
{
    let (t, w) = (x.binding.inputs[0], x.world.operator_graph);
    lemma_pinned(own_row());
    assert(x.binding.inputs.len() == 1 && x.contract.inputs.len() == 1 && x.contract.body.len()
        == 0);
    assert(shape_ok(x.contract, x.binding)) by {
        reveal(shape_ok);
        reveal(carries_ok);
        assert(x.contract.outputs[0].source == Operand::Input(0));
        assert(port_used(x.contract, 0));
        assert(output_follows(x.contract, x.binding, 0));
    }
    assert(graph_ok(w.nodes, w.kinds, x.contract, x.binding)) by {
        reveal(graph_ok);
    }
    assert(unit_keys_ok(w.nodes, n, x.contract, x.binding)) by {
        reveal(unit_keys_ok);
        reveal(item_key_ok);
        reveal(port_key_ok);
        reveal(read_with);
        assert(is_const(t.group, -3) && pinned_word(t.index) && pinned_flag(
            x.contract.inputs[0].members,
        ));
        assert(port_key_ok(w.nodes, n, x.contract, x.binding, 0));
    }
    reveal(unit_reads);
}

/// The unit fits a record of tokens, which names what its port has.
proof fn lemma_example_taken(x: NamedUnit, n: KeyParts, g: StepSchema, bt: Batch)
    requires
        example(x, n, g, bt),
    ensures
        items_fit(x.frame, n, x.contract, x.binding, InvocationKind::Tokens) && ports_fit(
            x.binding,
            InvocationKind::Tokens,
        ),
        ports_named(x.contract, x.binding, InvocationKind::Tokens),
        ranges_fit(x.frame, n, x.contract, x.binding, InvocationKind::Tokens),
{
    lemma_pinned(own_row());
    reveal(items_fit);
    reveal(ports_fit);
    // Its items are all rows of the record, and its one port has a pin: it names no row from a
    // number on.
    assert(ranges_fit(x.frame, n, x.contract, x.binding, InvocationKind::Tokens)) by {
        reveal(ranges_fit);
        reveal(ranges_live);
        assert(!range_items(n, x.contract, x.binding));
        assert(!range_port(x.binding, 0));
    }
    assert(ports_named(x.contract, x.binding, InvocationKind::Tokens)) by {
        reveal(ports_named);
        assert(x.binding.inputs[0].pin.get() is Some && x.binding.inputs[0].index.linear.terms.len()
            == 0);
    }
}

/// The six items name the six steps of the record.
proof fn lemma_example_items(x: NamedUnit, n: KeyParts, g: StepSchema, bt: Batch)
    requires
        example(x, n, g, bt),
    ensures
        items_ok(x.at(), x.names, batch_steps(bt.den(), bt.den().len() as int)),
{
    let b = bt.den();
    lemma_example_chains(g, bt);
    bt.lemma_batch();
    assert(batch_steps(b, 2) =~= Seq::new(6, |i: int| StepId((3 + i) as nat))) by {
        reveal_with_fuel(batch_steps, 3);
    }
    assert(batch_steps(b, 2).no_duplicates());
    lemma_batch_token_items(n, x.at(), b);
}

/// **The unit meets everything that the windows' proof asks of it**: it fits a record of tokens,
/// and the facts about the record's words hold together.
proof fn lemma_example_unit(
    x: NamedUnit,
    rec: InvocationWithGraph,
    n: KeyParts,
    g: StepSchema,
    bt: Batch,
)
    requires
        example(x, n, g, bt),
        rec.step_schema == g && rec.kind == SubmittedAs::Tokens(bt),
        rec.sub.names == x.names && rec.sub.args == x.args && rec.sub.steps == batch_steps(
            bt.den(),
            bt.den().len() as int,
        ),
        // The plan bounds no parameter, and no GPU has rows of its own.
        x.frame.params == IMap::<ParamId, ParamRange>::empty() && rec.param_names.per_gpu_counts
            == n.per_gpu_counts && rec.param_names.each == 0,
    ensures
        unit_given(x, rec, n),
{
    assert(in_frame(x.frame, x.args.ints)) by {
        reveal(in_frame);
    }
    assert(per_gpu_counts_agree(rec.param_names, n, x.frame));
    lemma_example_held(x, n, g, bt);
    lemma_example_checked(x, n, g, bt);
    lemma_example_taken(x, n, g, bt);
    lemma_example_items(x, n, g, bt);
    lemma_example_quiet(x, n, g, bt);
    // Its items are batch tokens, not old positions.
    assert(olds_counted(x.at(), rec.kind)) by {
        lemma_old_key(x.binding.item_group, x.binding.item_index);
        assert(is_const(x.binding.item_group, -2));
        reveal(olds_counted);
    }
}

/// The unit's one port reads no kept output and no step directly before its own batch token, and
/// its count has a value at each item.
proof fn lemma_example_quiet(x: NamedUnit, n: KeyParts, g: StepSchema, bt: Batch)
    requires
        example(x, n, g, bt),
    ensures
        members_counted(x),
        feeds_held(x, g, SubmittedAs::Tokens(bt)) && groups_held(x, g, SubmittedAs::Tokens(bt))
            && previous_step_ports_held(x, g, SubmittedAs::Tokens(bt)),
{
    lemma_example_six(x, n, g, bt);
    lemma_pinned(own_row());
    assert(x.contract.inputs.len() == 1 && x.binding.inputs.len() == 1);
    assert forall|i: int, p: int|
        0 <= i < x.items() && 0 <= p < x.contract.inputs.len() implies #[trigger] members_defined(
        x.memory,
        x.args,
        x.contract.inputs[p],
        i,
    ) by {
        lemma_example_count(x, n, g, bt, i);
    }
    // The port's index does not contain the member's index, so it does not count from a word of the
    // batch token.
    assert(!from_token_word(x.binding.inputs[0].index)) by {
        assert(x.binding.inputs[0].index.linear.terms.len() == 0 && seq![
            (1int, Var::Dim(DimId(1))),
        ].len() == 1);
    }
    reveal(last_members);
    assert(is_const(x.binding.inputs[0].group, -3) && x.binding.inputs[0].pin.get() is Some);
    reveal(feeds_held);
    reveal(groups_held);
    reveal(previous_step_ports_held);
}

/// The port's count has a value at each item: the word `has` of the item's request.
proof fn lemma_example_count(x: NamedUnit, n: KeyParts, g: StepSchema, bt: Batch, i: int)
    requires
        example(x, n, g, bt),
        0 <= i < 6,
    ensures
        members_defined(x.memory, x.args, x.contract.inputs[0], i),
{
    if i < 3 {
        lemma_row_count(x, n, g, bt, 0, i);
    } else {
        lemma_row_count(x, n, g, bt, 1, i - 3);
    }
}

/// `lemma_example_count` at batch token `i` of request `s`.
proof fn lemma_row_count(x: NamedUnit, n: KeyParts, g: StepSchema, bt: Batch, s: int, i: int)
    requires
        example(x, n, g, bt),
        0 <= s < 2 && 0 <= i < 3,
    ensures
        members_defined(x.memory, x.args, x.contract.inputs[0], 3 * s + i),
{
    let (f, b) = (tables(), bt.den());
    lemma_example_chains(g, bt);
    lemma_example_words(x.args, g, bt);
    bt.lemma_batch();
    lemma_pinned(own_row());
    lemma_own_row(x.args);
    assert(b[s].count == 3 && first_token_index(b, s) == 3 * s) by {
        if s == 0 {
            assert(b[0].count == bt.requests@[0].count);
        } else {
            assert(s == 1 && b[1].count == bt.requests@[1].count);
        }
    }
    lemma_piece_starts(x.memory, x.args, f, bt);
    lemma_batch_token_pin(x.memory, x.args, bt, f.cell_tables, own_row(), (s, i));
    lemma_block_word(x.args, 7, s);
    lemma_word_at_pinned_request(
        x.memory,
        x.args,
        f.recurrent_state.has,
        f.recurrent_state.has_kind,
        3 * s + i,
        s,
        block()[7 + s] as int,
    );
}

/// The pin has the required form and ranges over the two requests.
proof fn lemma_own_row(args: Args)
    ensures
        pin_form(own_row(), tables().cell_tables) && pin_count(args, own_row()) == 2,
{
    reveal_with_fuel(sum_terms, 1);
    reveal_with_fuel(sum_strides, 1);
}

} // verus!
