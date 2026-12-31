//! **The numbers of the run with a draft token**, for the proofs about a real session that are one
//! text for all examples (`args`, `chain`, `emits`, `kinds`, `blocks`). `told` beside it adds how
//! many records the run has.
use coral_runtime_table_checks::staged_facts::record_feed::FeedAt;
#[cfg(verus_keep_ghost)]
use {
    super::args::counts_known,
    super::deploy::*,
    super::fits::lemma_plan_frame,
    super::is_run::OneParts,
    super::run::{
        block_byte, chain_of, n_batch, n_records, n_rows, n_steps, plan_of, step_at, step_before,
        step_request, table_byte, takes_one,
    },
    super::plan_numbers::*,
    super::size::*,
    super::world::{lemma_run_args, run_args},
    coral_runtime_execution::session::{control::PageReusePolicy, opened_ok::OpenCtx},
    coral_runtime_execution::session::path::groups::path_state,
    coral_runtime_runner::runner::record::Doing,
    coral_runtime_plugin::plugin::backend::Backend,
    coral_spec::execution::plan_verifier::*,
    coral_spec::execution::kernel_contract::*,
    coral_runtime_session::execution_state::built_of::shown::ints_of,
    coral_spec::model::graph::StepId,
    coral_runtime_plugin::plugin::tensor::{lemma_u32s_words, u32_bytes, u32s_bytes},
    coral_spec::model::value::{TensorCodec, TensorDataV, WordKindData},
    coral_spec::execution::memory::*,
    vstd::view::View as _,
};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Places
/// On the GPU: the table, the token, the client's block, the logits.
pub const ON_GPU: (u64, u64, u64, u64) = (4096, 4608, 4352, 4864);

/// How many buffers the load plan has.
pub const LOAD_BUFFERS: usize = 3;

/// Where the table is staged.
pub const TABLE_STAGED: u64 = 8192;

/// A record's block is staged at one place.
pub open spec fn stages_block(first: u64) -> bool {
    first == 8448
}

/// Whether it is there.
pub fn check_staged_block(first: u64) -> (b: bool)
    ensures
        b == stages_block(first),
{
    first == 8448
}

/// How long it is.
pub fn read_block_len() -> (n: u64)
    ensures
        n == block_len(),
{
    80
}

/// The table's bytes, as the checkpoint's file has them.
// verus-lint: allow(bytes): the checkpoint's bytes, which a program compares
pub fn read_table_bytes() -> (r: [u8; 16])
    ensures
        r@ == Seq::new(16, |o: int| table_byte(o as nat)),
{
    let r: [u8; 16] = [0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0];
    proof {
        assert(r@ =~= Seq::new(16, |o: int| table_byte(o as nat)));
    }
    r
}

// ---------------------------------------------------------------- Words
/// The word in the token's leaf of step `s`.
pub open spec fn leaf_num(s: nat) -> int {
    if takes_one(s) {
        1
    } else {
        0
    }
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

/// The place of step `s` among its request's words.
pub open spec fn place_num(s: nat) -> int {
    if s <= 2 {
        0
    } else if s == 4 || s == 5 {
        2
    } else {
        1
    }
}

/// Setting `e` of step `s`: 0, but for the seed, the fifth: a client that names none gets its
/// request's number.
pub open spec fn setting_num(s: nat, e: int) -> int {
    if e == 4 {
        step_request(s) as int
    } else {
        0
    }
}

/// The settings of step `s`, as the rule gives them.
pub open spec fn settings_row(s: nat) -> TensorDataV {
    TensorDataV {
        codec: TensorCodec::Int(WordKindData::U32),
        shape: seq![7nat],
        bytes: Seq::new(
            28,
            |i: int|
                if i == 16 {
                    step_request(s) as u8
                } else {
                    0u8
                },
        ),
    }
}

/// They mean these numbers.
pub(crate) proof fn lemma_settings_row(s: nat)
    ensures
        settings_row(s).codec is Int && ints_of(settings_row(s)) == Seq::new(
            7,
            |e: int| setting_num(s, e) as real,
        ),
{
    let (r, w) = (settings_row(s), Seq::new(7, |e: int| setting_num(s, e) as u32));
    assert(step_request(s) == 0 || step_request(s) == 1);
    assert(u32_bytes(0) =~= seq![0u8, 0u8, 0u8, 0u8] && u32_bytes(1) =~= seq![1u8, 0u8, 0u8, 0u8]);
    assert(r.bytes =~= u32s_bytes(w));
    lemma_u32s_words(r, w);
    assert(r.words().len() == 7);
    assert(ints_of(r) =~= Seq::new(7, |e: int| setting_num(s, e) as real));
}

/// The block has the place at row `r` of record `k`, eight bytes, and the row's settings after the
/// tokens, four bytes each.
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

/// A step without one before it stands at place 0, and any other one place after the one before it.
pub(crate) proof fn lemma_step_known(s: nat)
    requires
        1 <= s < n_steps(),
    ensures
        match step_before(s) {
            None => place_num(s) == 0,
            Some(p) => 1 <= p < s && place_num(s) == place_num(p) + 1,
        },
{
}

/// The chain of batched request `r` of record `k` is of steps of the run, each after the one before
/// it.
pub(crate) proof fn lemma_chain_known(k: nat, r: nat)
    requires
        0 < k < n_records() && r < n_batch(k),
    ensures
        chain_of(k, r).len() > 0,
        forall|i: int|
            0 <= i < chain_of(k, r).len() ==> 1 <= (#[trigger] chain_of(k, r)[i]).0 < n_steps()
                && step_before(chain_of(k, r)[i].0) == if i == 0 {
                None::<nat>
            } else {
                Some(chain_of(k, r)[i - 1].0)
            },
{
}

/// Every row that a record has room for is one of its steps.
pub(crate) proof fn lemma_rows_full(k: nat)
    requires
        0 < k < n_records(),
    ensures
        n_rows(k) == ROWS,
{
}

/// The number of the word that step `s` gives: the other one than it takes in.
pub open spec fn token_num(s: nat) -> int {
    1 - leaf_num(s)
}

/// The steps whose outputs the GPU holds when record `k` starts: none, since no plan starts from
/// one.
pub open spec fn kept_before(k: nat) -> Seq<StepId> {
    Seq::empty()
}

// ---------------------------------------------------------------- The client's block
/// How many bytes it has: two positions, two tokens and the settings of two rows.
pub open spec fn block_len() -> nat {
    80
}

/// The table's upload.
pub open spec fn table_upload() -> AtomicEvent {
    upload(TABLE as nat, 4)
}

/// Its upload.
pub open spec fn block_upload() -> AtomicEvent {
    upload(3, 20)
}

/// The bytes at which no value stands are the block's: there are none.
// verus-lint: allow(bytes): the block's bytes, which the example compares one by one
pub open spec fn past_values(k: nat, block: Seq<u8>) -> bool {
    forall|o: int| 80 <= o < block_len() ==> #[trigger] block[o] == block_byte(k, o as nat)
}

/// What the state says of them: nothing.
pub open spec fn feed_there<P: PageReusePolicy, B: Backend, W>(x: OneParts<P, B, W>) -> bool {
    true
}

/// What verified startup says of the plan's feed table: nothing.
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

/// A record counts its rows and nothing else.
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
    lemma_run_args(k);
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
}

// ---------------------------------------------------------------- The plan's facts
/// The integers that a plan has are those of its records' arguments, and a token plan's row count
/// is at most the steps that it has room for.
pub(crate) proof fn lemma_params(k: nat)
    requires
        k < n_records(),
    ensures
        ({
            let f = one_d().plans[plan_of(k) as int].frame;
            &&& forall|x: ParamId| #[trigger]
                f.params.contains_key(x) <==> run_args(k).ints.contains_key(x)
            &&& k > 0 ==> f.params.contains_key(ParamId(0)) && f.params[ParamId(0)] == (ParamRange {
                lo: 1,
                hi: ROWS as int,
            }) && run_args(k).ints[ParamId(0)] == n_rows(k)
        }),
{
    hide(one_d);
    lemma_plan_frame(k);
    reveal(run_args);
}

/// **The entry and exit facts of the token plan past those that both examples have**: there are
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
                == states(picked_place(4), row_count(), row_name(5)),
{
}

} // verus!
