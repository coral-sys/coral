//! The check of a read of rows written in the same step (`check_same_step_kv_read`): the read's
//! slice, the KV write's output, the five carried facts and the record's link are the served forms
//! of `same_step_kv_read`, with their numbers read off the plan. Each form is built here as plan
//! data from those numbers and compared whole (`den` equality), so a plan that differs anywhere is
//! refused; nothing is matched loosely. Then `lemma_same_step_kv_read` gives `trans_named_ok` at
//! every argument the frame admits.
#![allow(clippy::len_zero, reason = "Verus specifies Vec::len, not is_empty")]
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
#![allow(
    clippy::manual_range_contains,
    reason = "verified exec code keeps the comparisons Verus has specifications for"
)]
mod exit;
mod facts;

use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_graph_ir::ids::*;
use coral_plan_ir::ids::*;
use crate::entry_page::*;
use crate::reach_values::*;
use crate::values_pieces::copy_linear;
#[cfg(verus_keep_ghost)]
use crate::values_in_window::window_start_fact;
use crate::values_in_window::window_start_fact_data;
use crate::values_kv_x::compute_page_dim;
use crate::same_step_kv_exit::*;
use crate::same_step_kv_read::*;
use crate::same_step_kv_read_proof::*;
#[cfg(verus_keep_ghost)]
use coral_plan_units::packed_out::slot_word;
use coral_plan_units::packed_out::{build_packed_guards, build_packed_pin};
use coral_plan_ir::terms::affine_eq;
pub use coral_plan_analysis::moved_tokens::data::{check_same_fact, linear_data, parameter_plus_data};
use coral_plan_ir::terms::target_eq;
use coral_plan_ir::terms::view_eq;
use coral_plan_analysis::word_range::check_index_below;
#[cfg(verus_keep_ghost)]
use crate::table_room::lemma_room;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::ranges::{params_in, within};
#[cfg(verus_keep_ghost)]
use crate::reach_reindex::stores_den;
use coral_spec::execution::plan_verifier::*;
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::{room::at_box, word_range::index_below};
use vstd::prelude::*;
use vstd::view::View as _;
use coral_spec::model::value::WordKindData;
// the trait behind `@`, which `execution::memory::View` hides

use facts::{block_table_fact_data, query_start_fact_data, readable_rows_fact_data, slot_fact_data};
pub use facts::token_position_link_data;

pub use exit::check_same_step_kv_exit;

verus! {

/// The magnitude that every number of a read stays below: far from the ends of `i64`, so the
/// builders' sums do not overflow.
pub const KV_READ_MAGNITUDE_BOUND: i64 = 0x100_0000_0000;

/// `SameStepKvReadSpec` as plan data, read off the plan's forms.
pub struct SameStepKvReadData {
    /// The buffer of the layer's page pool, which the write writes and the read reads.
    pub pool: BufferIx,
    /// Where the keys or the values start in the buffer, in bytes.
    pub base_byte_offset: i64,
    /// The bytes from one page to the next.
    pub page_bytes: i64,
    /// The bytes from one row of a page to the next.
    pub cached_position_bytes: i64,
    /// The elements of one row.
    pub elements_per_row: i64,
    /// The bytes of one cell.
    pub cell_width_bytes: u64,
    /// The codec of the cells.
    pub codec: u64,
    /// The value's node (base, sub).
    pub node: (u64, u64),
    /// The pool position of each batch token: `token_slot[t]` is i64 word `token_slot_table.1 + t`
    /// of buffer `token_slot_table.0`.
    pub token_slot_table: (BufferIx, i64),
    /// The pages of each request: `block_table[x]` is i32 word `block_table.1 + x` of buffer
    /// `block_table.0`. Entry `p` of request `s` is `x = pages_per_request * s + p`.
    pub block_table: (BufferIx, i64),
    /// The length of each request, in positions: `length[s]` is i32 word
    /// `request_length_table.1 + s` of buffer `request_length_table.0`.
    pub request_length_table: (BufferIx, i64),
    /// The first batch token of each request: `query_start[s]` is i32 word
    /// `query_start_offsets.1 + s` of buffer `query_start_offsets.0`.
    pub query_start_offsets: (BufferIx, i64),
    /// The parameter that holds the number `N` of live batch tokens.
    pub live_token_count_param: ParamIx,
    /// The parameter that holds the number `S` of live requests.
    pub live_request_count_param: ParamIx,
    /// The parameter that holds the number of pages in the pool.
    pub page_count_param: ParamIx,
    /// The entries of the block table that its facts cover: a term in the parameters.
    pub block_table_entry_bound: LinearData,
    /// The requests that the fact on the query starts covers: the most that the plan was captured
    /// for.
    pub request_capacity: i64,
    /// The stored rows of one page.
    pub rows_per_page: i64,
    /// The entries of one request in the block table: the most pages it lists.
    pub pages_per_request: i64,
    /// The bound of the row that the read names, in stored rows.
    pub max_rows_per_request: i64,
    /// How many pages of each request the store has given back, one word a request; `None` where
    /// every page stays.
    pub released_page_counts: Option<ReleasedPageCounts>,
    /// The positions for which the cache stores one row: row `i` is the value of position
    /// `k * i + k-1`.
    pub positions_per_stored_row: i64,
    /// How many stored rows each batch token reads, one word a token; `None`: those whose position
    /// is not past its own.
    pub readable_row_counts: Option<ReleasedPageCounts>,
}

/// A table of words (its buffer and the index of its first word) as the core's pair.
// verus-lint: allow(no-new-open-spec): a pair of casts the builders' ensures name
pub open spec fn table_den(b: (BufferIx, i64)) -> (BufferId, int) {
    (BufferId(b.0.0 as nat), b.1 as int)
}

impl SameStepKvReadData {
    /// The read that this data denotes.
    #[verifier::opaque]
    pub open spec fn den(self) -> SameStepKvReadSpec {
        SameStepKvReadSpec {
            pool: BufferId(self.pool.0 as nat),
            base_byte_offset: self.base_byte_offset as int,
            page_bytes: self.page_bytes as int,
            cached_position_bytes: self.cached_position_bytes as int,
            elements_per_row: self.elements_per_row as int,
            cell_type: DType { width: self.cell_width_bytes as nat },
            codec: CodecId(self.codec as nat),
            node: GraphNodeId { base: self.node.0 as nat, sub: self.node.1 as nat },
            token_slot_table: table_den(self.token_slot_table),
            block_table: table_den(self.block_table),
            request_length_table: table_den(self.request_length_table),
            query_start_offsets: table_den(self.query_start_offsets),
            live_token_count_param: ParamId(self.live_token_count_param.0 as nat),
            live_request_count_param: ParamId(self.live_request_count_param.0 as nat),
            page_count_param: ParamId(self.page_count_param.0 as nat),
            block_table_entry_bound: self.block_table_entry_bound.den(),
            request_capacity: self.request_capacity as int,
            rows_per_page: self.rows_per_page as int,
            pages_per_request: self.pages_per_request as int,
            max_rows_per_request: self.max_rows_per_request as int,
            released_page_counts: self.released_page_counts,
            positions_per_stored_row: self.positions_per_stored_row as int,
            readable_row_counts: self.readable_row_counts,
        }
    }
}

/// `x` is below the bound, with either sign.
// verus-lint: allow(no-new-open-spec): two comparisons every builder's overflow proof unfolds
pub open spec fn within_magnitude_bound(x: i64) -> bool {
    -KV_READ_MAGNITUDE_BOUND < x < KV_READ_MAGNITUDE_BOUND
}

/// Every number of the read is below the bound.
// verus-lint: allow(no-new-open-spec): the overflow bounds every builder unfolds
pub open spec fn read_numbers_bounded(kv: SameStepKvReadData) -> bool {
    &&& within_magnitude_bound(kv.base_byte_offset) && within_magnitude_bound(kv.page_bytes)
        && within_magnitude_bound(kv.cached_position_bytes) && within_magnitude_bound(
        kv.elements_per_row,
    ) && within_magnitude_bound(kv.request_capacity) && within_magnitude_bound(kv.rows_per_page)
        && within_magnitude_bound(kv.pages_per_request) && within_magnitude_bound(
        kv.max_rows_per_request,
    ) && kv.cell_width_bytes < KV_READ_MAGNITUDE_BOUND
    &&& within_magnitude_bound(kv.token_slot_table.1) && within_magnitude_bound(kv.block_table.1)
        && within_magnitude_bound(kv.request_length_table.1) && within_magnitude_bound(
        kv.query_start_offsets.1,
    )
    &&& 1 <= kv.positions_per_stored_row < KV_READ_MAGNITUDE_BOUND && -KV_READ_MAGNITUDE_BOUND
        < kv.positions_per_stored_row * kv.rows_per_page < KV_READ_MAGNITUDE_BOUND
}

pub(crate) fn check_magnitude(x: i64) -> (r: bool)
    ensures
        r == within_magnitude_bound(x),
{
    -KV_READ_MAGNITUDE_BOUND < x && x < KV_READ_MAGNITUDE_BOUND
}

/// `read_numbers_bounded`, computed.
pub(crate) fn check_read_numbers(kv: &SameStepKvReadData) -> (r: bool)
    ensures
        r ==> read_numbers_bounded(*kv),
{
    if !(check_magnitude(kv.base_byte_offset) && check_magnitude(kv.page_bytes) && check_magnitude(
        kv.cached_position_bytes,
    ) && check_magnitude(kv.elements_per_row) && check_magnitude(kv.request_capacity)
        && check_magnitude(kv.rows_per_page) && check_magnitude(kv.pages_per_request)
        && check_magnitude(kv.max_rows_per_request) && kv.cell_width_bytes
        < KV_READ_MAGNITUDE_BOUND as u64 && check_magnitude(kv.token_slot_table.1)
        && check_magnitude(kv.block_table.1) && check_magnitude(kv.request_length_table.1)
        && check_magnitude(kv.query_start_offsets.1) && 1 <= kv.positions_per_stored_row
        && check_magnitude(kv.positions_per_stored_row)) {
        return false;
    }
    // A page has rows; one that has none is refused here.

    if kv.rows_per_page <= 0 {
        return false;
    }
    proof {
        vstd::arithmetic::mul::lemma_mul_upper_bound(
            kv.positions_per_stored_row as int,
            0x100_0000_0000,
            kv.rows_per_page as int,
            0x100_0000_0000,
        );
        vstd::arithmetic::mul::lemma_mul_nonnegative(
            kv.positions_per_stored_row as int,
            kv.rows_per_page as int,
        );
    }
    kv.positions_per_stored_row as i128 * (kv.rows_per_page as i128)
        < KV_READ_MAGNITUDE_BOUND as i128
}

// ---------------------------------------------------------------- Building the forms
/// The constant `c`.
pub(crate) fn constant_data(c: i64) -> (r: LinearData)
    ensures
        r.den() == linear_sum(c as int, seq![]),
{
    let r = linear_data(c, vec![]);
    proof {
        assert(r.den().terms =~= seq![]);
        assert(r.den().stride_terms =~= seq![]);
    }
    r
}

/// `k + a * pt[i]`.
pub(crate) fn one_coordinate_data(k: i64, a: i64, i: u64) -> (r: LinearData)
    ensures
        r.den() == linear_sum(k as int, seq![(a as int, coordinate_var(i as nat))]),
{
    let r = linear_data(k, vec![(a, VarData::Dim(i))]);
    proof {
        assert(r.den().terms =~= seq![(a as int, coordinate_var(i as nat))]);
        assert(r.den().stride_terms =~= seq![]);
    }
    r
}

/// `k + a1 * pt[i1] + a2 * pt[i2]`.
pub(crate) fn two_coordinates_data(k: i64, t1: (i64, u64), t2: (i64, u64)) -> (r: LinearData)
    ensures
        r.den() == linear_sum(
            k as int,
            seq![
                (t1.0 as int, coordinate_var(t1.1 as nat)),
                (t2.0 as int, coordinate_var(t2.1 as nat)),
            ],
        ),
{
    let r = linear_data(k, vec![(t1.0, VarData::Dim(t1.1)), (t2.0, VarData::Dim(t2.1))]);
    proof {
        assert(r.den().terms =~= seq![
            (t1.0 as int, coordinate_var(t1.1 as nat)),
            (t2.0 as int, coordinate_var(t2.1 as nat)),
        ]);
        assert(r.den().stride_terms =~= seq![]);
    }
    r
}

/// `k + a1 * pt[i1] + a2 * pt[i2] + a3 * pt[i3]`.
fn three_coordinates_data(k: i64, t1: (i64, u64), t2: (i64, u64), t3: (i64, u64)) -> (r: LinearData)
    ensures
        r.den() == linear_sum(
            k as int,
            seq![
                (t1.0 as int, coordinate_var(t1.1 as nat)),
                (t2.0 as int, coordinate_var(t2.1 as nat)),
                (t3.0 as int, coordinate_var(t3.1 as nat)),
            ],
        ),
{
    let r = linear_data(
        k,
        vec![(t1.0, VarData::Dim(t1.1)), (t2.0, VarData::Dim(t2.1)), (t3.0, VarData::Dim(t3.1))],
    );
    proof {
        assert(r.den().terms =~= seq![
            (t1.0 as int, coordinate_var(t1.1 as nat)),
            (t2.0 as int, coordinate_var(t2.1 as nat)),
            (t3.0 as int, coordinate_var(t3.1 as nat)),
        ]);
        assert(r.den().stride_terms =~= seq![]);
    }
    r
}

/// The word `b.1 + k + pt[i]` of `b.0`.
fn word_at_coordinate_data(b: (BufferIx, i64), k: i64, i: u64, kind: WordKindData) -> (r: WordData)
    requires
        within_magnitude_bound(b.1),
        -2 <= k <= 2,
    ensures
        r.den() == word_at_coordinate(table_den(b), k as int, i as nat, kind.den()),
{
    WordData { buffer: b.0, index: one_coordinate_data(b.1 + k, 1, i), kind }
}

/// `block_table[pages_per_request * pt[i] + pt[j]]`.
fn block_table_word_data(kv: &SameStepKvReadData, i: u64, j: u64) -> (r: WordData)
    requires
        read_numbers_bounded(*kv),
    ensures
        r.den() == block_table_word(kv.den(), i as nat, j as nat),
{
    proof {
        reveal(SameStepKvReadData::den);
    }
    WordData {
        buffer: kv.block_table.0,
        index: two_coordinates_data(kv.block_table.1, (kv.pages_per_request, i), (1, j)),
        kind: WordKindData::I32,
    }
}

/// An affine term with no word.
pub(crate) fn affine_no_word_data(l: LinearData) -> (r: AffineData)
    ensures
        r.den() == affine_sum(l.den(), seq![]),
{
    let r = AffineData { linear: l, words: vec![] };
    proof {
        assert(r.den().words =~= seq![]);
    }
    r
}

/// An affine term with one word.
pub(crate) fn affine_one_word_data(l: LinearData, k1: i64, w1: WordData) -> (r: AffineData)
    ensures
        r.den() == affine_sum(l.den(), seq![(k1 as int, w1.den())]),
{
    let ghost (ld, wd) = (l.den(), w1.den());
    let r = AffineData { linear: l, words: vec![(k1, w1)] };
    proof {
        assert(r.den().words =~= seq![(k1 as int, wd)]);
    }
    r
}

/// An affine term with two words.
pub(crate) fn affine_two_words_data(
    l: LinearData,
    kw1: (i64, WordData),
    kw2: (i64, WordData),
) -> (r: AffineData)
    ensures
        r.den() == affine_sum(
            l.den(),
            seq![(kw1.0 as int, kw1.1.den()), (kw2.0 as int, kw2.1.den())],
        ),
{
    let ghost (d1, d2) = ((kw1.0 as int, kw1.1.den()), (kw2.0 as int, kw2.1.den()));
    let r = AffineData { linear: l, words: vec![kw1, kw2] };
    proof {
        assert(r.den().words =~= seq![d1, d2]);
    }
    r
}

/// An affine term with three words.
pub(crate) fn affine_three_words_data(
    l: LinearData,
    kw1: (i64, WordData),
    kw2: (i64, WordData),
    kw3: (i64, WordData),
) -> (r: AffineData)
    ensures
        r.den() == affine_sum(
            l.den(),
            seq![
                (kw1.0 as int, kw1.1.den()),
                (kw2.0 as int, kw2.1.den()),
                (kw3.0 as int, kw3.1.den()),
            ],
        ),
{
    let ghost (d1, d2, d3) = (
        (kw1.0 as int, kw1.1.den()),
        (kw2.0 as int, kw2.1.den()),
        (kw3.0 as int, kw3.1.den()),
    );
    let r = AffineData { linear: l, words: vec![kw1, kw2, kw3] };
    proof {
        assert(r.den().words =~= seq![d1, d2, d3]);
    }
    r
}

/// An affine term whose words are two lists, one after the other.
pub(crate) fn affine_joined_words_data(
    l: LinearData,
    a: Vec<(i64, WordData)>,
    b: Vec<(i64, WordData)>,
) -> (r: AffineData)
    ensures
        r.den() == affine_sum(
            l.den(),
            a@.map_values(|w: (i64, WordData)| (w.0 as int, w.1.den())) + b@.map_values(
                |w: (i64, WordData)| (w.0 as int, w.1.den()),
            ),
        ),
{
    let ghost (port_view, vb) = (a@, b@);
    let (mut words, mut b) = (a, b);
    words.append(&mut b);
    let r = AffineData { linear: l, words };
    proof {
        let den = |w: (i64, WordData)| (w.0 as int, w.1.den());
        assert(r.words@ =~= port_view + vb);
        assert((port_view + vb).map_values(den) =~= port_view.map_values(den) + vb.map_values(den));
    }
    r
}

/// An affine term whose only word, if there is one, is word `pt[row]` of the table `f`, `k` times.
fn affine_optional_word_data(l: LinearData, f: &Option<ReleasedPageCounts>, k: i64, row: u64) -> (r:
    AffineData)
    ensures
        r.den() == affine_sum(l.den(), left_words(*f, k as int, row as nat)),
{
    AffineData { linear: l, words: left_words_x(f, k, row) }
}

pub(crate) fn query_start_word_data(kv: &SameStepKvReadData, k: i64, i: u64) -> (r: WordData)
    requires
        read_numbers_bounded(*kv),
        0 <= k <= 1,
    ensures
        r.den() == query_start_word(kv.den(), k as int, i as nat),
{
    proof {
        reveal(SameStepKvReadData::den);
    }
    word_at_coordinate_data(kv.query_start_offsets, k, i, WordKindData::I32)
}

pub(crate) fn request_length_word_data(kv: &SameStepKvReadData, i: u64) -> (r: WordData)
    requires
        read_numbers_bounded(*kv),
    ensures
        r.den() == request_length_word(kv.den(), i as nat),
{
    proof {
        reveal(SameStepKvReadData::den);
    }
    word_at_coordinate_data(kv.request_length_table, 0, i, WordKindData::I32)
}

fn token_slot_word_data(kv: &SameStepKvReadData) -> (r: WordData)
    requires
        read_numbers_bounded(*kv),
    ensures
        r.den() == token_slot_word(kv.den()),
{
    proof {
        reveal(SameStepKvReadData::den);
    }
    word_at_coordinate_data(kv.token_slot_table, 0, 0, WordKindData::I64)
}

// The read: its five guards, the same-step guard, its cell, the view without the same-step guard.
pub(crate) fn read_guard_query_start_data(kv: &SameStepKvReadData) -> (r: AffineData)
    requires
        read_numbers_bounded(*kv),
    ensures
        r.den() == read_guard_query_start(kv.den()),
{
    proof {
        reveal(SameStepKvReadData::den);
    }
    reveal(read_guard_query_start);
    affine_one_word_data(one_coordinate_data(0, 1, 0), -1, query_start_word_data(kv, 0, 3))
}

pub(crate) fn read_guard_query_end_data(kv: &SameStepKvReadData) -> (r: AffineData)
    requires
        read_numbers_bounded(*kv),
    ensures
        r.den() == read_guard_query_end(kv.den()),
{
    proof {
        reveal(SameStepKvReadData::den);
    }
    reveal(read_guard_query_end);
    affine_one_word_data(one_coordinate_data(-1, -1, 0), 1, query_start_word_data(kv, 1, 3))
}

pub(crate) fn read_guard_causal_data(kv: &SameStepKvReadData) -> (r: AffineData)
    requires
        read_numbers_bounded(*kv),
    ensures
        r.den() == read_guard_causal(kv.den()),
{
    proof {
        reveal(SameStepKvReadData::den);
    }
    reveal(read_guard_causal);
    match kv.readable_row_counts {
        None => affine_two_words_data(
            two_coordinates_data(
                1 - kv.positions_per_stored_row,
                (1, 0),
                (-kv.positions_per_stored_row, 1),
            ),
            (1, request_length_word_data(kv, 3)),
            (-1, query_start_word_data(kv, 1, 3)),
        ),
        Some(_) => affine_optional_word_data(
            one_coordinate_data(-1, -1, 1),
            &kv.readable_row_counts,
            1,
            0,
        ),
    }
}

pub(crate) fn read_guard_row_lower_data(kv: &SameStepKvReadData) -> (r: AffineData)
    requires
        read_numbers_bounded(*kv),
    ensures
        r.den() == read_guard_row_lower(kv.den()),
{
    proof {
        reveal(SameStepKvReadData::den);
    }
    reveal(read_guard_row_lower);
    affine_optional_word_data(
        three_coordinates_data(0, (1, 1), (-kv.rows_per_page, 4), (-1, 5)),
        &kv.released_page_counts,
        -kv.rows_per_page,
        3,
    )
}

pub(crate) fn read_guard_row_upper_data(kv: &SameStepKvReadData) -> (r: AffineData)
    requires
        read_numbers_bounded(*kv),
    ensures
        r.den() == read_guard_row_upper(kv.den()),
{
    proof {
        reveal(SameStepKvReadData::den);
    }
    reveal(read_guard_row_upper);
    affine_optional_word_data(
        three_coordinates_data(0, (-1, 1), (kv.rows_per_page, 4), (1, 5)),
        &kv.released_page_counts,
        kv.rows_per_page,
        3,
    )
}

fn read_guard_same_step_data(kv: &SameStepKvReadData) -> (r: AffineData)
    requires
        read_numbers_bounded(*kv),
    ensures
        r.den() == read_guard_same_step(kv.den()),
{
    proof {
        reveal(SameStepKvReadData::den);
    }
    reveal(read_guard_same_step);
    affine_three_words_data(
        one_coordinate_data(kv.positions_per_stored_row - 1, kv.positions_per_stored_row, 1),
        (-1, request_length_word_data(kv, 3)),
        (1, query_start_word_data(kv, 1, 3)),
        (-1, query_start_word_data(kv, 0, 3)),
    )
}

pub(crate) fn read_cell_offset_data(kv: &SameStepKvReadData) -> (r: AffineData)
    requires
        read_numbers_bounded(*kv),
    ensures
        r.den() == read_cell_offset(kv.den()),
{
    proof {
        reveal(SameStepKvReadData::den);
    }
    reveal(read_cell_offset);
    affine_one_word_data(
        two_coordinates_data(
            kv.base_byte_offset,
            (kv.cached_position_bytes, 5),
            (kv.cell_width_bytes as i64, 2),
        ),
        kv.page_bytes,
        block_table_word_data(kv, 3, 4),
    )
}

/// The read's view without its same-step guard (what the plan's port is): `same_step_read_view`
/// minus its last guard.
#[verifier::opaque]
pub open spec fn port_read_view(kv: SameStepKvReadSpec) -> View {
    View {
        rank: 6,
        bounds: seq![
            parameter_plus(kv.live_token_count_param, 0),
            linear_sum(kv.max_rows_per_request, seq![]),
            linear_sum(kv.elements_per_row, seq![]),
            parameter_plus(kv.live_request_count_param, 0),
            linear_sum(kv.pages_per_request, seq![]),
            linear_sum(kv.rows_per_page, seq![]),
        ],
        guards: seq![
            read_guard_query_start(kv),
            read_guard_query_end(kv),
            read_guard_causal(kv),
            read_guard_row_lower(kv),
            read_guard_row_upper(kv),
        ],
        cells: seq![Cell { buffer: kv.pool, offset: read_cell_offset(kv), dtype: kv.cell_type }],
        write_units: seq![],
        codec: kv.codec,
        lane: linear_sum(0, seq![]),
    }
}

/// The port's slice by the same-step guard is the read of `same_step_kv_read`.
proof fn lemma_read_slice(kv: SameStepKvReadSpec, t: TargetName)
    ensures
        restrict(
            MemAssert::Stores { view: port_read_view(kv), target: t },
            read_guard_same_step(kv),
        ) == (MemAssert::Stores { view: same_step_read_view(kv), target: t }),
{
    reveal(restrict);
    reveal(same_step_read_view);
    reveal(port_read_view);
    assert(port_read_view(kv).guards.push(read_guard_same_step(kv)) =~= same_step_read_view(
        kv,
    ).guards);
}

pub(crate) fn port_read_view_data(kv: &SameStepKvReadData) -> (r: ViewData)
    requires
        read_numbers_bounded(*kv),
    ensures
        r.den() == port_read_view(kv.den()),
{
    proof {
        reveal(SameStepKvReadData::den);
        reveal(port_read_view);
    }
    let ghost kv_spec = kv.den();
    let bounds =
        vec![
        parameter_plus_data(kv.live_token_count_param, 0),
        constant_data(kv.max_rows_per_request),
        constant_data(kv.elements_per_row),
        parameter_plus_data(kv.live_request_count_param, 0),
        constant_data(kv.pages_per_request),
        constant_data(kv.rows_per_page),
    ];
    let guards =
        vec![
        read_guard_query_start_data(kv),
        read_guard_query_end_data(kv),
        read_guard_causal_data(kv),
        read_guard_row_lower_data(kv),
        read_guard_row_upper_data(kv),
    ];
    let cell = CellData {
        buffer: kv.pool,
        offset: read_cell_offset_data(kv),
        width: kv.cell_width_bytes,
    };
    let r = ViewData {
        rank: 6,
        bounds,
        guards,
        cells: vec![cell],
        write_units: vec![],
        codec: kv.codec,
        lane: constant_data(0),
    };
    proof {
        reveal(ViewData::den);
        assert(linears_den(r.bounds@) =~= port_read_view(kv_spec).bounds);
        assert(affines_den(r.guards@) =~= port_read_view(kv_spec).guards);
        assert(cells_den(r.cells@) =~= port_read_view(kv_spec).cells);
        assert(cells_den(r.write_units@) =~= port_read_view(kv_spec).write_units);
    }
    r
}

// The write.
fn write_guard_slot_live_data(kv: &SameStepKvReadData) -> (r: AffineData)
    requires
        read_numbers_bounded(*kv),
    ensures
        r.den() == write_guard_slot_live(kv.den()),
{
    proof {
        reveal(SameStepKvReadData::den);
    }
    reveal(write_guard_slot_live);
    affine_one_word_data(constant_data(0), 1, token_slot_word_data(kv))
}

fn write_guard_slot_upper_data(kv: &SameStepKvReadData) -> (r: AffineData)
    requires
        read_numbers_bounded(*kv),
    ensures
        r.den() == write_guard_slot_upper(kv.den()),
{
    proof {
        reveal(SameStepKvReadData::den);
    }
    reveal(write_guard_slot_upper);
    affine_one_word_data(
        two_coordinates_data(0, (kv.rows_per_page, 3), (1, 4)),
        -1,
        token_slot_word_data(kv),
    )
}

fn write_guard_slot_lower_data(kv: &SameStepKvReadData) -> (r: AffineData)
    requires
        read_numbers_bounded(*kv),
    ensures
        r.den() == write_guard_slot_lower(kv.den()),
{
    proof {
        reveal(SameStepKvReadData::den);
    }
    reveal(write_guard_slot_lower);
    affine_one_word_data(
        two_coordinates_data(0, (-kv.rows_per_page, 3), (-1, 4)),
        1,
        token_slot_word_data(kv),
    )
}

fn write_cell_offset_data(kv: &SameStepKvReadData) -> (r: AffineData)
    requires
        read_numbers_bounded(*kv),
    ensures
        r.den() == write_cell_offset(kv.den()),
{
    proof {
        reveal(SameStepKvReadData::den);
    }
    reveal(write_cell_offset);
    let d = compute_page_dim(kv.positions_per_stored_row);
    affine_no_word_data(
        three_coordinates_data(
            kv.base_byte_offset,
            (kv.page_bytes, d),
            (kv.cached_position_bytes, d + 1),
            (kv.cell_width_bytes as i64, 2),
        ),
    )
}

/// `pool_row_bound`, as plan data.
fn pool_row_bound_data(kv: &SameStepKvReadData) -> (r: LinearData)
    ensures
        r.den() == pool_row_bound(kv.den()),
{
    proof {
        reveal(SameStepKvReadData::den);
    }
    let r = LinearData {
        constant: 1,
        terms: vec![(kv.rows_per_page, VarData::Param(kv.page_count_param))],
        stride_terms: vec![],
    };
    proof {
        assert(r.den().terms =~= pool_row_bound(kv.den()).terms);
        assert(r.den().stride_terms =~= pool_row_bound(kv.den()).stride_terms);
    }
    r
}

/// The words of the token slots, and that `token_slot_word` is the word of one.
fn token_slot_table_of(kv: &SameStepKvReadData) -> (r: (BufferIx, i64, WordKindData))
    ensures
        slot_word(r) == token_slot_word(kv.den()),
{
    proof {
        reveal(SameStepKvReadData::den);
    }
    let r = (kv.token_slot_table.0, kv.token_slot_table.1, WordKindData::I64);
    proof {
        assert(slot_word(r).index.terms =~= token_slot_word(kv.den()).index.terms);
        assert(slot_word(r).index.stride_terms =~= token_slot_word(kv.den()).index.stride_terms);
    }
    r
}

fn kv_write_view_data(kv: &SameStepKvReadData) -> (r: ViewData)
    requires
        read_numbers_bounded(*kv) && 0 < kv.rows_per_page,
    ensures
        r.den() == kv_write_view(kv.den()),
{
    proof {
        reveal(SameStepKvReadData::den);
    }
    let ghost kv_spec = kv.den();
    reveal(kv_write_view);
    let (rank, bounds, guards) = if kv.positions_per_stored_row == 1 {
        (
            5,
            vec![
                parameter_plus_data(kv.live_token_count_param, 0),
                constant_data(1),
                constant_data(kv.elements_per_row),
                parameter_plus_data(kv.page_count_param, 0),
                constant_data(kv.rows_per_page),
            ],
            vec![write_guard_slot_live_data(kv), write_guard_slot_upper_data(kv), write_guard_slot_lower_data(kv)],
        )
    } else {
        let bounds =
            vec![
            parameter_plus_data(kv.live_token_count_param, 0),
            constant_data(1),
            constant_data(kv.elements_per_row),
            pool_row_bound_data(kv),
            parameter_plus_data(kv.page_count_param, 0),
            constant_data(kv.rows_per_page),
        ];
        (
            6,
            bounds,
            build_packed_guards(
                token_slot_table_of(kv),
                kv.positions_per_stored_row,
                kv.rows_per_page,
            ),
        )
    };
    let cell = CellData {
        buffer: kv.pool,
        offset: write_cell_offset_data(kv),
        width: kv.cell_width_bytes,
    };
    let cell2 = CellData {
        buffer: kv.pool,
        offset: write_cell_offset_data(kv),
        width: kv.cell_width_bytes,
    };
    let r = ViewData {
        rank,
        bounds,
        guards,
        cells: vec![cell],
        write_units: vec![cell2],
        codec: kv.codec,
        lane: constant_data(0),
    };
    proof {
        reveal(ViewData::den);
        assert(linears_den(r.bounds@) =~= kv_write_view(kv_spec).bounds);
        assert(affines_den(r.guards@) =~= kv_write_view(kv_spec).guards);
        assert(cells_den(r.cells@) =~= kv_write_view(kv_spec).cells);
        assert(cells_den(r.write_units@) =~= kv_write_view(kv_spec).write_units);
    }
    r
}

fn kv_write_target_data(kv: &SameStepKvReadData) -> (r: TargetData)
    requires
        0 < kv.positions_per_stored_row,
    ensures
        r.den() == kv_write_target(kv.den()),
{
    proof {
        reveal(SameStepKvReadData::den);
        lemma_no_pin();
    }
    let pin = if kv.positions_per_stored_row == 1 {
        None
    } else {
        Some(
            build_packed_pin(
                token_slot_table_of(kv),
                kv.positions_per_stored_row,
                pool_row_bound_data(kv),
            ),
        )
    };
    TargetData {
        node: NodeIdData { base: NodeIx(kv.node.0), sub: kv.node.1 },
        group: affine_no_word_data(constant_data(-2)),
        index: affine_no_word_data(one_coordinate_data(0, 1, 0)),
        element: affine_no_word_data(one_coordinate_data(0, 1, 2)),
        pin,
    }
}

// The facts.
fn slot_fact_guard_query_start_data(kv: &SameStepKvReadData) -> (r: AffineData)
    requires
        read_numbers_bounded(*kv),
    ensures
        r.den() == slot_fact_guard_query_start(kv.den()),
{
    proof {
        reveal(SameStepKvReadData::den);
    }
    reveal(slot_fact_guard_query_start);
    affine_one_word_data(one_coordinate_data(0, 1, 0), -1, query_start_word_data(kv, 0, 1))
}

fn slot_fact_guard_query_end_data(kv: &SameStepKvReadData) -> (r: AffineData)
    requires
        read_numbers_bounded(*kv),
    ensures
        r.den() == slot_fact_guard_query_end(kv.den()),
{
    proof {
        reveal(SameStepKvReadData::den);
    }
    reveal(slot_fact_guard_query_end);
    affine_one_word_data(one_coordinate_data(-1, -1, 0), 1, query_start_word_data(kv, 1, 1))
}

// ---------------------------------------------------------------- Reading the numbers off the plan
/// The parameter a bound names alone (`1 * p`), if it does.
pub(crate) fn param_of(l: &LinearData) -> (r: Option<ParamIx>) {
    if l.terms.len() != 1 || l.terms[0].0 != 1 || l.constant != 0 {
        return None;
    }
    match l.terms[0].1 {
        VarData::Param(p) => Some(p),
        _ => None,
    }
}

/// The first word of a term: its buffer and its index's constant.
fn first_word_table(a: &AffineData) -> (r: Option<(BufferIx, i64)>) {
    if a.words.len() == 0 {
        return None;
    }
    Some((a.words[0].1.buffer, a.words[0].1.index.constant))
}

/// The table of the only word that `a` loads, if it loads one: the counts of released pages, in a
/// page guard; the counts of readable rows, in the guard on them.
pub(crate) fn only_word_table(a: &AffineData) -> (r: Option<ReleasedPageCounts>) {
    if a.words.len() != 1 {
        return None;
    }
    let w = &a.words[0].1;
    Some(ReleasedPageCounts { buffer: w.buffer.0, at: w.index.constant, kind: w.kind })
}

/// The bound of a rank-1 `AllHold`.
fn fact_bound(x: &AssertData) -> (r: Option<&LinearData>) {
    match x {
        AssertData::AllHold { bounds, .. } => {
            if bounds.len() != 1 {
                return None;
            }
            Some(&bounds[0])
        },
        _ => None,
    }
}

/// For how many positions the cache stores one row, off the row's name: the factor of its
/// coordinate in the index.
fn positions_per_stored_row_of(t: &TargetData) -> (r: Option<i64>) {
    if t.index.linear.terms.len() != 1 {
        return None;
    }
    Some(t.index.linear.terms[0].0)
}

/// The numbers of the read, off the port's view and name, the guard of the slice, the write's view
/// and target, and the carried facts: five, and two more where the read has a count of readable
/// rows. Untrusted: every form is rebuilt from them and compared whole (`check_same_step_kv_read`).
fn read_data_of_port(
    read: (&ViewData, &TargetData),
    same_step_guard: &AffineData,
    write_view: &ViewData,
    write_target: &TargetData,
    facts: &Vec<AssertData>,
) -> (r: Option<SameStepKvReadData>)
    ensures
        r matches Some(kv) ==> read_numbers_bounded(kv) && facts@.len() == (
        if kv.readable_row_counts is Some {
            7int
        } else {
            5
        }),
{
    let (port_view, t) = read;
    if port_view.cells.len() != 1 || port_view.bounds.len() != 6 || port_view.guards.len() != 5 || (
    write_view.bounds.len() != 5 && write_view.bounds.len() != 6) || write_view.guards.len() == 0 {
        return None;
    }
    let closed = only_word_table(&port_view.guards[2]);
    if facts.len() != (if closed.is_some() {
        7
    } else {
        5
    }) {
        return None;
    }
    let cell = &port_view.cells[0];
    if cell.offset.linear.terms.len() != 2 || cell.offset.words.len() != 1 {
        return None;
    }
    let bt = (cell.offset.words[0].1.buffer, cell.offset.words[0].1.index.constant);
    let starts = first_word_table(&port_view.guards[0])?;
    let lens = first_word_table(same_step_guard)?;
    let slot = first_word_table(&write_view.guards[0])?;
    let kv = SameStepKvReadData {
        pool: cell.buffer,
        base_byte_offset: cell.offset.linear.constant,
        page_bytes: cell.offset.words[0].0,
        cached_position_bytes: cell.offset.linear.terms[0].0,
        elements_per_row: port_view.bounds[2].constant,
        cell_width_bytes: cell.width,
        codec: port_view.codec,
        node: (write_target.node.base.0, write_target.node.sub),
        token_slot_table: slot,
        block_table: bt,
        request_length_table: lens,
        query_start_offsets: starts,
        live_token_count_param: param_of(&port_view.bounds[0])?,
        live_request_count_param: param_of(&port_view.bounds[3])?,
        page_count_param: param_of(&write_view.bounds[write_view.bounds.len() - 2])?,
        block_table_entry_bound: copy_linear(fact_bound(&facts[2])?),
        request_capacity: fact_bound(&facts[4])?.constant,
        rows_per_page: port_view.bounds[5].constant,
        pages_per_request: port_view.bounds[4].constant,
        max_rows_per_request: port_view.bounds[1].constant,
        released_page_counts: only_word_table(&port_view.guards[3]),
        positions_per_stored_row: positions_per_stored_row_of(t)?,
        readable_row_counts: closed,
    };
    if !check_read_numbers(&kv) {
        return None;
    }
    Some(kv)
}

/// The read's key is `(s, closing_place(j))`, element `e`, of the read's node.
fn check_read_target(kv: &SameStepKvReadData, t: &TargetData) -> (r: bool)
    requires
        read_numbers_bounded(*kv),
    ensures
        r ==> is_read_target(kv.den(), t.den()),
{
    proof {
        reveal(SameStepKvReadData::den);
        reveal(is_read_target);
    }
    t.node.base.0 == kv.node.0 && t.node.sub == kv.node.1 && affine_eq(
        &t.group,
        &affine_no_word_data(one_coordinate_data(0, 1, 3)),
    ) && affine_eq(
        &t.index,
        &affine_no_word_data(
            one_coordinate_data(kv.positions_per_stored_row - 1, kv.positions_per_stored_row, 1),
        ),
    ) && affine_eq(&t.element, &affine_no_word_data(one_coordinate_data(0, 1, 2)))
}

/// The frame's ranges keep the parameters defined and the live requests within the two facts'
/// bounds.
fn check_args(kv: &SameStepKvReadData, ps: &Vec<(i64, i64)>) -> (r: bool)
    requires
        read_numbers_bounded(*kv),
    ensures
        r ==> forall|args: Args| #[trigger]
            params_in(args, ps@) ==> same_step_args_ok(kv.den(), args),
{
    proof {
        reveal(SameStepKvReadData::den);
        reveal(same_step_args_ok);
    }
    let np = ps.len();
    if kv.live_token_count_param.0 >= np as u64 || kv.live_request_count_param.0 >= np as u64
        || kv.page_count_param.0 >= np as u64 {
        return false;
    }
    let hi = ps[kv.live_request_count_param.0 as usize].1;
    assert(hi == ps@[kv.live_request_count_param.0 as int].1);
    if !(0 < kv.rows_per_page && 0 < kv.pages_per_request && 0 <= hi && hi < KV_READ_MAGNITUDE_BOUND
        && hi <= kv.request_capacity) {
        return false;
    }
    // Page `p` of request `s` is entry `pages_per_request * s + p`: below the table facts' bound
    // for every live request the frame admits.

    let at = two_coordinates_data(0, (kv.pages_per_request, 0), (1, 1));
    let bs =
        vec![parameter_plus_data(kv.live_request_count_param, 0), constant_data(kv.pages_per_request)];
    if !check_index_below(ps, &at, &kv.block_table_entry_bound, &bs) {
        return false;
    }
    proof {
        assert forall|args: Args| #[trigger] params_in(args, ps@) implies same_step_args_ok(
            kv.den(),
            args,
        ) by {
            reveal(params_in);
            assert(ps@[kv.live_token_count_param.0 as int]
                == ps@[kv.live_token_count_param.0 as int]);
            assert(ps@[kv.live_request_count_param.0 as int]
                == ps@[kv.live_request_count_param.0 as int]);
            assert(ps@[kv.page_count_param.0 as int] == ps@[kv.page_count_param.0 as int]);
            assert(args.ints.contains_key(ParamId(kv.live_token_count_param.0 as nat)) && within(
                args.ints[ParamId(kv.live_token_count_param.0 as nat)],
                ps@[kv.live_token_count_param.0 as int],
            ));
            assert(args.ints.contains_key(ParamId(kv.live_request_count_param.0 as nat)) && within(
                args.ints[ParamId(kv.live_request_count_param.0 as nat)],
                ps@[kv.live_request_count_param.0 as int],
            ));
            let kv_spec = kv.den();
            assert(linears_den(bs@) =~= seq![
                parameter_plus(kv_spec.live_request_count_param, 0),
                linear_sum(kv_spec.pages_per_request, seq![]),
            ]);
            assert forall|pt: Point, q: Point|
                #![trigger eval_linear(args, pt, at.den()), eval_linear(args, q, kv_spec.block_table_entry_bound)]
                in_box(args, pt, 2, linears_den(bs@)) implies {
                &&& eval_linear(args, pt, at.den()) is Some && 0 <= eval_linear(
                    args,
                    pt,
                    at.den(),
                )->Some_0
                &&& eval_linear(args, q, kv_spec.block_table_entry_bound) is Some && eval_linear(
                    args,
                    pt,
                    at.den(),
                )->Some_0 < eval_linear(args, q, kv_spec.block_table_entry_bound)->Some_0
            } by {
                reveal(index_below);
                assert(at_box(args, pt, linears_den(bs@)));
            }
            lemma_room(kv_spec, args, at.den(), linears_den(bs@));
            assert(args.ints.contains_key(ParamId(kv.page_count_param.0 as nat)) && within(
                args.ints[ParamId(kv.page_count_param.0 as nat)],
                ps@[kv.page_count_param.0 as int],
            ));
        }
    }
    true
}

/// Every carried fact is the served form at its index: the slot fact's two halves, the table facts'
/// two, the start fact.
fn check_step_facts(kv: &SameStepKvReadData, facts: &Vec<AssertData>) -> (r: bool)
    requires
        read_numbers_bounded(*kv),
        facts@.len() >= 5,
    ensures
        r ==> facts@[0].den() == slot_fact(kv.den(), 0) && facts@[1].den() == slot_fact(kv.den(), 1)
            && facts@[2].den() == block_table_fact(kv.den(), 0) && facts@[3].den()
            == block_table_fact(kv.den(), 1) && facts@[4].den() == query_start_fact(kv.den()),
{
    proof {
        reveal(SameStepKvReadData::den);
    }
    check_same_fact(&facts[0], &slot_fact_data(kv, 0)) && check_same_fact(
        &facts[1],
        &slot_fact_data(kv, 1),
    ) && check_same_fact(&facts[2], &block_table_fact_data(kv, 0)) && check_same_fact(
        &facts[3],
        &block_table_fact_data(kv, 1),
    ) && check_same_fact(&facts[4], &query_start_fact_data(kv))
}

/// Where the read has a count of readable rows, the last two facts are the two on it.
fn check_readable_rows_facts(kv: &SameStepKvReadData, facts: &Vec<AssertData>) -> (r: bool)
    requires
        read_numbers_bounded(*kv),
        kv.readable_row_counts is Some ==> facts@.len() == 7,
    ensures
        r ==> (kv.readable_row_counts matches Some(w) ==> facts@[5].den() == window_start_fact(
            kv.den(),
            w,
        ) && facts@[6].den() == readable_rows_fact(kv.den(), w)),
{
    match &kv.readable_row_counts {
        None => true,
        Some(w) => check_same_fact(&facts[5], &window_start_fact_data(kv, w)) && check_same_fact(
            &facts[6],
            &readable_rows_fact_data(kv, w),
        ),
    }
}

/// **The read of the rows this step wrote, checked**: the port's view `read`, sliced by
/// `same_step_guard` (the complement of the split), is the served read of the rows this step wrote,
/// its source `src` is the KV write's output, and its carried facts `facts` are the slot, table and
/// start facts, and the two on the count of readable rows, if there is one. Then, for the names
/// that obey the returned link, the source gives the slice at every argument the frame's ranges
/// admit.
pub fn check_same_step_kv_read(
    ps: &Vec<(i64, i64)>,
    read: (&ViewData, &TargetData),
    same_step_guard: &AffineData,
    src: (&ViewData, &TargetData),
    facts: &Vec<AssertData>,
    fc: (Ghost<Seq<(MemAssert, IntFactSource)>>, Ghost<int>),
) -> (r: Option<NameLinkData>)
    requires
        fc.0@.len() == facts@.len(),
        forall|k: int|
            0 <= k < facts@.len() ==> (#[trigger] fc.0@[k]).0 == facts@[k].den() && fact_live_at(
                fc.0@[k].1,
                fc.1@,
            ),
    ensures
        r matches Some(l) ==> forall|args: Args| #[trigger]
            params_in(args, ps@) ==> trans_named_ok(
                args,
                stores_den(*src.0, *src.1),
                restrict(stores_den(*read.0, *read.1), same_step_guard.den()),
                fc.0@,
                fc.1@,
                l.den(),
            ),
{
    proof {
        reveal(SameStepKvReadData::den);
    }
    let (port_view, t) = read;
    let (write_view, write_target) = src;
    let kv = read_data_of_port(read, same_step_guard, write_view, write_target, facts)?;
    if !(0 < kv.rows_per_page && view_eq(port_view, &port_read_view_data(&kv)) && check_read_target(
        &kv,
        t,
    ) && affine_eq(same_step_guard, &read_guard_same_step_data(&kv)) && view_eq(
        write_view,
        &kv_write_view_data(&kv),
    ) && target_eq(write_target, &kv_write_target_data(&kv)) && check_step_facts(&kv, facts)
        && check_readable_rows_facts(&kv, facts) && check_args(&kv, ps)) {
        return None;
    }
    let l = token_position_link_data(&kv);
    proof {
        let kv_spec = kv.den();
        let (fs, c0) = (fc.0@, fc.1@);
        reveal(stores_den);
        lemma_read_slice(kv_spec, t.den());
        assert forall|args: Args| #[trigger] params_in(args, ps@) implies trans_named_ok(
            args,
            stores_den(*write_view, *write_target),
            restrict(stores_den(*port_view, *t), same_step_guard.den()),
            fs,
            c0,
            l.den(),
        ) by {
            reveal(trans_named_ok);
            reveal(facts_live);
            assert(same_step_args_ok(kv_spec, args));
            assert forall|cx: CodecEnv, m: Mem, names: Names, env: Env| #[trigger]
                holds(
                    cx,
                    m,
                    args,
                    names,
                    restrict(stores_den(*port_view, *t), same_step_guard.den()),
                    env,
                ) || (holds(cx, m, args, names, stores_den(*write_view, *write_target), env)
                    && facts_live(fs, c0, m, args) && link_holds(l.den(), m, args, names) ==> holds(
                    cx,
                    m,
                    args,
                    names,
                    restrict(stores_den(*port_view, *t), same_step_guard.den()),
                    env,
                )) by {
                if holds(cx, m, args, names, stores_den(*write_view, *write_target), env)
                    && facts_live(fs, c0, m, args) && link_holds(l.den(), m, args, names) {
                    assert(int_fact_holds(m, args, fs[0].0));
                    assert(int_fact_holds(m, args, fs[1].0));
                    assert(int_fact_holds(m, args, fs[2].0));
                    assert(int_fact_holds(m, args, fs[3].0));
                    assert(int_fact_holds(m, args, fs[4].0));
                    assert(readable_rows_facts_hold(m, args, kv_spec)) by {
                        if kv.readable_row_counts is Some {
                            assert(int_fact_holds(m, args, fs[5].0) && int_fact_holds(
                                m,
                                args,
                                fs[6].0,
                            ));
                        }
                    }
                    lemma_same_step_kv_read(cx, m, args, names, env, kv_spec, t.den());
                }
            }
        }
    }
    Some(l)
}

// ---------------------------------------------------------------- The pool exits
fn exit_guard_within_length_data(kv: &SameStepKvReadData) -> (r: AffineData)
    requires
        read_numbers_bounded(*kv),
    ensures
        r.den() == exit_guard_within_length(kv.den()),
{
    proof {
        reveal(SameStepKvReadData::den);
    }
    reveal(exit_guard_within_length);
    affine_one_word_data(
        one_coordinate_data(-kv.positions_per_stored_row, -kv.positions_per_stored_row, 0),
        1,
        request_length_word_data(kv, 2),
    )
}

fn exit_guard_row_lower_data(kv: &SameStepKvReadData) -> (r: AffineData)
    requires
        read_numbers_bounded(*kv),
    ensures
        r.den() == exit_guard_row_lower(kv.den()),
{
    proof {
        reveal(SameStepKvReadData::den);
    }
    reveal(exit_guard_row_lower);
    affine_optional_word_data(
        three_coordinates_data(0, (1, 0), (-kv.rows_per_page, 3), (-1, 4)),
        &kv.released_page_counts,
        -kv.rows_per_page,
        2,
    )
}

fn exit_guard_row_upper_data(kv: &SameStepKvReadData) -> (r: AffineData)
    requires
        read_numbers_bounded(*kv),
    ensures
        r.den() == exit_guard_row_upper(kv.den()),
{
    proof {
        reveal(SameStepKvReadData::den);
    }
    reveal(exit_guard_row_upper);
    affine_optional_word_data(
        three_coordinates_data(0, (-1, 0), (kv.rows_per_page, 3), (1, 4)),
        &kv.released_page_counts,
        kv.rows_per_page,
        2,
    )
}

fn exit_guard_same_step_data(kv: &SameStepKvReadData) -> (r: AffineData)
    requires
        read_numbers_bounded(*kv),
    ensures
        r.den() == exit_guard_same_step(kv.den()),
{
    proof {
        reveal(SameStepKvReadData::den);
    }
    reveal(exit_guard_same_step);
    affine_three_words_data(
        one_coordinate_data(kv.positions_per_stored_row - 1, kv.positions_per_stored_row, 0),
        (-1, request_length_word_data(kv, 2)),
        (1, query_start_word_data(kv, 1, 2)),
        (-1, query_start_word_data(kv, 0, 2)),
    )
}

/// The exit fact as the plan states it: `same_step_exit_view` without its same-step guard.
#[verifier::opaque]
pub open spec fn pool_exit_view(kv: SameStepKvReadSpec) -> View {
    View {
        rank: 5,
        bounds: seq![
            linear_sum(kv.max_rows_per_request, seq![]),
            linear_sum(kv.elements_per_row, seq![]),
            parameter_plus(kv.live_request_count_param, 0),
            linear_sum(kv.pages_per_request, seq![]),
            linear_sum(kv.rows_per_page, seq![]),
        ],
        guards: seq![
            exit_guard_within_length(kv),
            exit_guard_row_lower(kv),
            exit_guard_row_upper(kv),
        ],
        cells: seq![Cell { buffer: kv.pool, offset: exit_cell_offset(kv), dtype: kv.cell_type }],
        write_units: seq![],
        codec: kv.codec,
        lane: linear_sum(0, seq![]),
    }
}

} // verus!
