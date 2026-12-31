//! **The numbers of the run on the builder's plans**, for the proofs about a real session that are
//! one text for all examples (`args`, `chain`, `emits`, `kinds`, `blocks`): what `crate::told` has,
//! for a block with a part of 256 bytes a value and five parameters.
//!
//! **One thing is a premise here and no fact of the session** (`zeros_between`): the bytes of a
//! record's block at which no value stands are 0. No kernel reads them, but the host's fill and the
//! upload copy them, so the run has to name them, and nothing that a session proves of a record
//! speaks of them. The session makes a block of zeros and writes the values alone: that is read in
//! its code, not proved. `tests/built_run.rs` looks at a real record's block.
use coral_runtime_table_checks::staged_facts::record_feed::FeedAt;
#[cfg(verus_keep_ghost)]
pub(crate) use crate::told::{
    kept_before, leaf_num, lemma_chain_known, lemma_rows_full, lemma_settings_row,
    lemma_step_known, place_num, setting_num, settings_row, token_num,
};
#[cfg(verus_keep_ghost)]
use {
    super::args::counts_known,
    super::copy_forms::lemma_plan_keys,
    super::deploy::*,
    super::is_run::OneParts,
    super::plan_numbers::*,
    super::run::*,
    super::size::*,
    super::world::{lemma_run_args, run_args, run_ints},
    coral_runtime_execution::session::{
        control::PageReusePolicy,
        opened_ok::OpenCtx,
        path::{args_of::lemma_args_keys, groups::path_state},
    },
    coral_runtime_runner::runner::record::Doing,
    coral_runtime_plugin::plugin::backend::Backend,
    coral_spec::execution::plan_verifier::*,
    coral_spec::execution::kernel_contract::*,
    coral_spec::execution::memory::*,
    vstd::view::View as _,
};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Places
/// On the GPU: the table, the token, the client's block, the logits.
pub const ON_GPU: (u64, u64, u64, u64) = (
    super::places::ON_GPU.0,
    super::places::ON_GPU.3,
    super::places::ON_GPU.1,
    super::places::ON_GPU.2,
);

/// How many records the session runs, the load's among them.
pub const RECORDS: u64 = 3;

/// How many buffers the load plan has.
pub const LOAD_BUFFERS: usize = 3;

/// The addresses between which the records' names lie: a source of 16 bytes and two blocks, each at
/// a multiple of 256 and with a spare byte after it.
pub const NAMED: (u64, u64) = (super::places::AS_MADE.0 + 16, super::places::NAMES.2 + 768 + 1);

/// Where the table is staged.
pub const TABLE_STAGED: u64 = super::places::STAGED.0;

/// A record's block is staged at one place.
pub open spec fn stages_block(first: u64) -> bool {
    first == super::places::STAGED.1
}

/// Whether it is there.
pub fn check_staged_block(first: u64) -> (b: bool)
    ensures
        b == stages_block(first),
{
    first == super::places::STAGED.1
}

/// How long it is.
pub fn read_block_len() -> (n: u64)
    ensures
        n == block_len(),
{
    768
}

/// The table's bytes, as the checkpoint's file has them.
// verus-lint: allow(bytes): the checkpoint's bytes, which a program compares
pub fn read_table_bytes() -> (r: [u8; 16])
    ensures
        r@ == Seq::new(16, |o: int| table_byte(o as nat)),
{
    let r: [u8; 16] = [0, 0, 0, 0, 0, 0, 0x80, 0x3f, 0, 0, 0x80, 0x3f, 0, 0, 0, 0];
    proof {
        assert(r@ =~= Seq::new(16, |o: int| table_byte(o as nat)));
    }
    r
}

// ---------------------------------------------------------------- The client's block
/// How many bytes it has: a part of 256 for the token, the settings and the position each.
pub open spec fn block_len() -> nat {
    768
}

/// A value stands at byte `o` of the block.
pub open spec fn has_value(o: int) -> bool {
    ||| TOKEN_AT <= o < TOKEN_AT + 4
    ||| SETTINGS_AT <= o < SETTINGS_AT + 28
    ||| POSITION_AT <= o < POSITION_AT + 8
}

/// Its four bytes are the block's, at row `r` of record `k`.
pub(crate) proof fn lemma_leaf_back(k: nat, r: nat, b: Seq<u8>)
    requires
        0 < k < n_records() && r < n_rows(k) && b.len() == 4 && le_u32(b) == leaf_num(
            step_at(k, r),
        ),
    ensures
        forall|i: int|
            0 <= i < 4 ==> #[trigger] b[i] == block_byte(k, (TOKEN_AT + 4 * r + i) as nat),
{
}

/// The block has the place of row `r` of record `k`, eight bytes, and the row's settings, four
/// bytes each.
pub(crate) proof fn lemma_row_bytes(k: nat, r: nat)
    requires
        0 < k < n_records() && r < n_rows(k),
    ensures
        0 <= place_num(step_at(k, r)) < 256 && block_byte(k, (POSITION_AT + 8 * r) as nat)
            == place_num(step_at(k, r)),
        forall|o: nat|
            POSITION_AT + 8 * r < o < POSITION_AT + 8 * r + 8 ==> #[trigger] block_byte(k, o) == 0,
        forall|e: int|
            0 <= e < 7 ==> 0 <= #[trigger] setting_num(step_at(k, r), e) < 256 && block_byte(
                k,
                (SETTINGS_AT + 28 * r + 4 * e) as nat,
            ) == setting_num(step_at(k, r), e),
        forall|o: nat|
            SETTINGS_AT + 28 * r <= o < SETTINGS_AT + 28 * r + 28 && o % 4 != 0
                ==> #[trigger] block_byte(k, o) == 0,
{
}

/// The bytes at which no value stands are the block's.
// verus-lint: allow(bytes): the block's bytes, which the example compares one by one
pub open spec fn past_values(k: nat, block: Seq<u8>) -> bool {
    forall|o: int|
        0 <= o < block_len() && !has_value(o) ==> #[trigger] block[o] == block_byte(k, o as nat)
}

/// **The premise**: in the block that the fill of a record's inbox read, each byte at which no
/// value stands is 0.
pub open spec fn zeros_between<P: PageReusePolicy, B: Backend, W>(x: OneParts<P, B, W>) -> bool {
    forall|k: int, i: int, o: int|
        #![trigger x.path.lists.0[k].ws[i].work->Host_from@[o]]
        0 < k < x.path.lists.0.len() && 0 <= i < x.path.lists.0[k].ws.len()
            && x.path.lists.0[k].ws[i].work is Host && 0 <= o < block_len() && !has_value(o)
            ==> x.path.lists.0[k].ws[i].work->Host_from@[o] == 0
}

/// What is asked of the state about them: the premise.
pub open spec fn feed_there<P: PageReusePolicy, B: Backend, W>(x: OneParts<P, B, W>) -> bool {
    zeros_between(x)
}

/// What verified startup says of the plan's feed table: nothing, since there is none.
pub open spec fn feed_opened(f: Option<FeedAt>) -> bool {
    true
}

/// So any startup will do.
pub fn check_feed_opened(_f: &Option<FeedAt>) -> (b: bool)
    ensures
        b ==> feed_opened(*_f),
{
    true
}

/// So they are right, in the block that a record's fill read.
pub(crate) proof fn lemma_past_values<P: PageReusePolicy, B: Backend, W>(
    x: OneParts<P, B, W>,
    k: nat,
    i: int,
    block: Seq<u8>,
)
    requires
        feed_there(x) && 0 < k < n_records() && k < x.path.lists.0.len() && 0 <= i
            < x.path.lists.0[k as int].ws.len(),
        x.path.lists.0[k as int].ws[i].work matches Doing::Host { from, .. } && from@ == block
            && block.len() == block_len(),
    ensures
        past_values(k, block),
{
    assert forall|o: int| 0 <= o < block_len() && !has_value(o) implies #[trigger] block[o]
        == block_byte(k, o as nat) by {
        assert(x.path.lists.0[k as int].ws[i].work->Host_from@[o] == 0);
    }
}

// ---------------------------------------------------------------- The plan's facts
/// **A record counts what the run's does**: each parameter but the rows has one value in its plan.
pub(crate) proof fn lemma_counts<P: PageReusePolicy, B: Backend, W>(
    x: OneParts<P, B, W>,
    c: OpenCtx,
    k: nat,
)
    requires
        path_state(x.path, one_d()) && k < n_records() && k < x.path.lists.2.len()
            && x.path.lists.2[k as int].plan == plan_of(k),
    ensures
        counts_known(x.path.lists.2[k as int].args, k),
{
    hide(one_d);
    lemma_run_args(k);
    lemma_params(k);
    lemma_args_keys(x.path, one_d(), k as int);
    let (f, a) = (one_d().plans[plan_of(k) as int].frame, x.path.lists.2[k as int].args);
    assert forall|p: ParamId| #[trigger]
        run_args(k).ints.contains_key(p) && (k == 0 || p != rows_param()) implies a.ints[p]
        == run_args(k).ints[p] by {
        assert(f.params.contains_key(p));
    }
}

/// The integers that a plan has are those of its records' arguments, each at both ends of its
/// range.
pub(crate) proof fn lemma_params(k: nat)
    requires
        k < n_records(),
    ensures
        ({
            let f = one_d().plans[plan_of(k) as int].frame;
            &&& forall|x: ParamId| #[trigger]
                f.params.contains_key(x) <==> run_args(k).ints.contains_key(x)
            &&& forall|x: ParamId| #[trigger]
                f.params.contains_key(x) ==> f.params[x].lo == run_args(k).ints[x] && f.params[x].hi
                    == run_args(k).ints[x]
            &&& k > 0 ==> f.params.contains_key(rows_param()) && f.params[rows_param()] == (
            ParamRange { lo: 1, hi: ROWS as int }) && run_args(k).ints[rows_param()] == n_rows(k)
        }),
{
    hide(one_d);
    super::copies::lemma_parts();
    lemma_plan_keys(k);
    lemma_run_args(k);
    assert(load_execution_plan().frame == load_memory() && token_execution_plan().frame
        == token_memory());
    let f = one_d().plans[plan_of(k) as int].frame;
    assert forall|x: ParamId| #[trigger] f.params.contains_key(x) implies f.params[x].lo
        == run_ints(k)[x] && f.params[x].hi == run_ints(k)[x] by {
        assert(x.0 == 0 || x.0 == 1 || x.0 == 2 || x.0 == 3 || x.0 == 4);
    }
}

/// **The entry and exit facts of the token plan past those that the examples have**: there are
/// none.
pub(crate) proof fn lemma_more_facts()
    ensures
        token_execution_plan().entry.len() >= 4 && token_execution_plan().exit.len() >= 2,
        forall|i: int|
            4 <= i < token_execution_plan().entry.len() ==> ((
            #[trigger] token_execution_plan().entry[i]) matches MemAssert::Stores { target, .. }
                ==> target.group.linear.constant != -3 && target.group.linear.constant > -5),
        forall|i: int|
            2 <= i < token_execution_plan().exit.len() ==> #[trigger] token_execution_plan().exit[i]
                == states(picked_place(PICKED), row_count(), row_name(5)),
{
}

} // verus!
