//! What the unit's proof needs of an input port at the unit's entry: `port_covered` (every member
//! has a count, a length and one point an element) and `port_quiet` (no event of the unit writes a
//! word that the port loads). Which ports have both is `port_points`' to say, for all of them by
//! one rule.
//!
//! Beside it stands what the output of a piece still needs of its pin (`starts_known`: the first
//! event asks that no request ends before it starts, a fact that loads each start), and which ports
//! count closed blocks by lengths of a buffer (`counts_blocks`), which other parts of the plan
//! verifier ask.
#![allow(
    non_shorthand_field_patterns,
    reason = "Verus writes out the fields of a let-else pattern"
)]
use crate::before_record::find_member_block;
use crate::counts::*;
use coral_plan_analysis::blocks::*;
use coral_plan_analysis::coverage::*;
use coral_plan_ir::data::*;
use coral_plan_analysis::defined::*;
use coral_plan_analysis::moved_tokens::data::*;
use coral_plan_ir::facts::*;
use coral_plan_ir::ids::*;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::inside::{buf_ready, lemma_frame_params};
use crate::page_out::*;
#[cfg(verus_keep_ghost)]
use crate::paged_read::entry; // the core's contract has another one
use crate::group_read::*;
use crate::key_forms::*;
use crate::request_tokens::*;
use crate::paged_read::*;
use coral_plan_analysis::ranges::*;
use crate::read_check::*;
use crate::read_points::*;
use crate::window_read_check::*;
use crate::window_read::*;
use crate::unit::*;
use crate::unit_pick::*;
use crate::unit_sound::*;
use crate::words::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::kernel_contract::view_single;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- Statements
/// `w` reads entries `0..c` of the i32 table in buffer `b`, one an item.
#[verifier::opaque]
pub open spec fn table_view(w: View, b: TableAt, c: int) -> bool {
    &&& w.rank == 3 && w.bounds == seq![lin_c(c), lin_c(1), lin_c(1)] && w.guards.len() == 0
        && w.cells.len() == 1
    &&& w.cells[0].buffer == BufferId(b.buf as nat) && w.cells[0].dtype.width == 4
    &&& w.cells[0].offset == (Affine {
        linear: dims_lin(4 * b.at, seq![(4, 0)]),
        words: Seq::empty(),
    })
}

/// Some event declares that it reads the first `c` entries of the i32 table `b`.
#[verifier::opaque]
pub open spec fn table_read(es: Seq<EventData>, b: TableAt, c: int) -> bool {
    exists|j: int, i: int|
        0 <= j < es.len() && 0 <= i < es[j].reads@.len() && #[trigger] table_view(
            es[j].reads@[i].den(),
            b,
            c,
        )
}

/// Where a word counts a token's closed blocks, some event declares that it reads that word of the
/// most tokens that a step may have, `ps` the ranges of the parameters: the contract says what its
/// call loads. That no other call writes the word beside this one is the conflict rule's, by the
/// facts that speak of it.
// verus-lint: allow(no-new-open-spec): names one view of the reads
pub open spec fn count_read(es: Seq<EventData>, ps: Seq<Ivl>, x: ReadForm) -> bool {
    x.ends matches Some(w) ==> x.token_count_param < ps.len() && table_read(
        es,
        w.closed,
        ps[x.token_count_param as int].1 as int,
    )
}

/// The index `a` of a name goes with what a read counts: where a member is a block, it is the
/// position that ends it, with the length that the facts have; where a member is a position, it is
/// not the end of a block.
// verus-lint: allow(no-new-open-spec): the names proof reads it of each port
pub open spec fn named_as_counted(ends: Option<ClosedAt>, a: Affine) -> bool {
    match ends {
        Some(w) => block_end(a, w.block as int),
        None => !by_blocks(a),
    }
}

/// Port `p` counts its members, blocks of two positions or more, by a word that the facts of the
/// unit's first event fix, over the starts and the lengths, and its name goes with it. The lengths
/// lie in buffer `lens`: the count is as good as they are.
#[verifier::opaque]
pub open spec fn counts_blocks(
    f: FrameData,
    k: ContractData,
    b: BindingData,
    p: int,
    lens: u64,
) -> bool {
    0 <= p < k.inputs@.len() && p < b.inputs@.len() && exists|x: ReadForm| #[trigger]
        x.port(k.inputs@[p].den(), k.items.den()) && x.facts(entry_facts(k.events@), f.params@)
            && x.ends is Some && x.lens.buf == lens && named_as_counted(
            x.ends,
            b.inputs@[p].index.den(),
        )
}

/// A unit's plan data, the arguments of a step, and the range of its item count.
pub ghost struct UnitIn {
    /// The frame and the arguments.
    pub a: FrameArgs,
    /// The contract.
    pub k: ContractData,
    /// The binding.
    pub b: BindingData,
    /// The item count's range.
    pub n: Ivl,
}

impl UnitIn {
    /// `h` is this unit at an entry where its first event's facts hold.
    #[verifier::opaque]
    pub open spec fn at(self, h: Here) -> bool {
        &&& h.k == self.k.den() && h.b == self.b.den() && h.args == self.a.args
        &&& self.a.ok() && self.k.events@.len() > 0
        &&& items_in(h.k, h.args, h.m, self.n)
        &&& ints_hold(asserts_den(entry_facts(self.k.events@)), h.m, h.args)
    }

    /// The bytes event `j` writes from the memory `m`.
    // verus-lint: allow(no-new-open-spec): an alias
    pub open spec fn writes(self, j: int, m: Mem) -> ISet<Addr> {
        views_write_bytes(m, self.a.args, self.k.events@[j].den().writes)
    }

    /// Event `j` exists and its facts hold at `m`.
    // verus-lint: allow(no-new-open-spec): an alias
    pub open spec fn runs(self, j: int, m: Mem) -> bool {
        0 <= j < self.k.events@.len() && ints_hold(self.k.events@[j].den().int_pre, m, self.a.args)
    }
}

/// The parts of `UnitIn::at`, and what the frame gives.
pub proof fn lemma_unit_in(h: Here, x: UnitIn)
    requires
        x.at(h),
    ensures
        h.k == x.k.den() && h.b == x.b.den() && h.args == x.a.args,
        x.a.ok() && x.k.events@.len() > 0,
        items_in(h.k, h.args, h.m, x.n),
        eval_affine(h.m, h.args, Seq::empty(), h.k.items) is Some,
        ints_hold(asserts_den(entry_facts(x.k.events@)), h.m, h.args),
        params_in(h.args, x.a.f.params@),
        bases_in(h.args, x.a.f.buffers@.len()),
{
    reveal(UnitIn::at);
    let f = x.a.f;
    lemma_frame_params(x.a.d, x.a.q, h.args, f);
    assert(bases_in(h.args, f.buffers@.len())) by {
        reveal(bases_in);
        assert forall|b: BufferId|
            b.0 < f.buffers@.len() implies #[trigger] h.args.base.contains_key(b) by {
            assert(buf_ready(h.args, f, b.0 as int));
        }
    }
}

/// What the unit's proof needs of port `p` at entry: member counts and lengths, one point an
/// element and no other, and the pin's own clauses.
#[verifier::opaque]
pub open spec fn port_covered(h: Here, p: int, len: u64) -> bool {
    let q = h.k.inputs[p];
    &&& port_lens_ok(h.k, h.args, h.m, q, len)
    &&& forall|i: int, j: int, e: int|
        0 <= i < h.n() && 0 <= j < member_count(h.m, h.args, q, i) && 0 <= e < member_len(
            h.args,
            q.view,
            i,
            j,
        ) ==> #[trigger] has_point(h.m, h.args, q.view, i, j, e)
    &&& one_point(h.m, h.args, q.view)
    &&& q.zero.len() == 0 && h.b.inputs[p].pin == q.pin
    &&& q.pin.get() matches Some(c) ==> pin_bound(h.k, q.view, 0, c, h.args, h.m)
}

/// The writes `z` miss every word port `p`'s view, name and member count load.
#[verifier::opaque]
pub open spec fn port_quiet(h: Here, p: int, z: ISet<Addr>) -> bool {
    let q = h.k.inputs[p];
    &&& view_words(h.args, q.view, h.b.inputs[p]).disjoint(z)
    &&& forall|i: int|
        0 <= i < h.n() ==> (#[trigger] pin_reads(h.args, q.pin, i, q.members)).disjoint(z)
}

// ---------------------------------------------------------------- The words of the read
// ---------------------------------------------------------------- Executable
/// The name of the read's value is pinned otherwise, or loads a word.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const READ_NAME: &'static str =
    "a paged read's name does not read the token's request, or loads an index word";

/// No event says that it reads the word that counts each token's closed blocks.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const READ_COUNTED: &'static str =
    "no event declares that it reads the number of closed blocks of every token";

/// The read counts blocks of one length, and its name has those of another, or every position; or
/// it counts positions, and its name has the ends of blocks.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const READ_BLOCK: &'static str =
    "a paged read's name is not the position that ends the member's block, of the length that its facts count";

/// `table_view`.
pub(crate) fn check_table_view(w: &ViewData, b: TableAt, c: i128) -> (ok: bool)
    ensures
        ok ==> table_view(w.den(), b, c as int),
{
    if w.rank != 3 || w.bounds.len() != 3 || !w.guards.is_empty() || w.cells.len() != 1 {
        return false;
    }
    if !check_is_constant_linear(&w.bounds[0], c) || !check_is_constant_linear(&w.bounds[1], 1)
        || !check_is_constant_linear(&w.bounds[2], 1) {
        return false;
    }
    let x = &w.cells[0];
    let l = &x.offset.linear;
    if x.buffer.0 != b.buf || x.width != 4 || !x.offset.words.is_empty() || l.constant as i128 != 4
        * b.at as i128 || l.terms.len() != 1 || !l.stride_terms.is_empty() {
        return false;
    }
    match l.terms[0].1 {
        VarData::Dim(0) if l.terms[0].0 == 4 => {},
        _ => return false,
    }
    proof {
        reveal(table_view);
        reveal(ViewData::den);
        assert(x.offset.den().linear.terms =~= seq![(4int, Var::Dim(DimId(0)))]);
        assert(x.offset.den().linear.stride_terms =~= Seq::empty());
        assert(x.offset.den().words =~= Seq::empty());
        assert(w.den().bounds =~= seq![lin_c(c as int), lin_c(1), lin_c(1)]);
        assert(w.den().cells[0] == x.den());
        assert(x.offset.den().linear.terms =~= dims_lin(4 * b.at, seq![(4, 0)]).terms);
        assert(x.offset.den().linear == dims_lin(4 * b.at, seq![(4, 0)]));
    }
    true
}

/// `table_read`, decided.
#[allow(clippy::ptr_arg, reason = "the plan data holds Vecs, and their views are what the statements read")]
fn check_table_read(es: &Vec<EventData>, b: TableAt, c: i128, steps: &mut u64) -> (ok: bool)
    ensures
        ok ==> table_read(es@, b, c as int),
{
    let mut j: usize = 0;
    while j < es.len()
        decreases es@.len() - j,
    {
        let vs = &es[j].reads;
        let mut i: usize = 0;
        while i < vs.len()
            invariant
                j < es@.len(),
                *vs == es@[j as int].reads,
            decreases vs@.len() - i,
        {
            *steps = steps.saturating_add(1);
            if check_table_view(&vs[i], b, c) {
                proof {
                    reveal(table_read);
                    assert(table_view(es@[j as int].reads@[i as int].den(), b, c as int));
                }
                return true;
            }
            i += 1;
        }
        j += 1;
    }
    false
}

/// `named_as_counted`, decided.
fn check_named_as_counted(ends: &Option<ClosedAt>, a: &AffineData) -> (r: bool)
    ensures
        r ==> named_as_counted(*ends, a.den()),
{
    match ends {
        Some(w) => block_end_is(a, w.block),
        None => !check_by_blocks(a),
    }
}

/// `counts_blocks`, decided, with the buffer of the lengths: a port that does not show it is no
/// such read.
pub fn find_blocks_counted_lengths(
    f: &FrameData,
    k: &ContractData,
    b: &BindingData,
    p: usize,
    steps: &mut u64,
) -> (r: Option<u64>)
    ensures
        r matches Some(lens) ==> counts_blocks(*f, *k, *b, p as int, lens),
{
    if p >= k.inputs.len() || p >= b.inputs.len() || k.events.is_empty() || !check_by_blocks(
        &b.inputs[p].index,
    ) {
        return None;
    }
    match find_read(&k.inputs[p], &k.items, &k.events[0].int_pre, &f.params, steps) {
        Ok(x) => {
            let ok = x.ends.is_some() && check_named_as_counted(&x.ends, &b.inputs[p].index);
            proof {
                reveal(counts_blocks);
                if ok {
                    assert(x.form().port(k.inputs@[p as int].den(), k.items.den()));
                }
            }
            if ok {
                Some(x.lens.buf)
            } else {
                None
            }
        },
        Err(_) => None,
    }
}

/// Whether the name goes with what the read `x` counts: `named_as_counted` and `count_read`.
fn check_read_named(
    f: &FrameData,
    k: &ContractData,
    index: &AffineData,
    x: &PagedReadData,
    steps: &mut u64,
) -> (r: Result<(), &'static str>)
    ensures
        r is Ok ==> named_as_counted(x.ends, index.den()) && count_read(
            k.events@,
            f.params@,
            x.form(),
        ),
{
    if !check_named_as_counted(&x.ends, index) {
        return Err(READ_BLOCK);
    }
    if let Some(w) = &x.ends {
        if x.token_count_param >= f.params.len() as u64 || !check_table_read(
            &k.events,
            w.closed,
            f.params[x.token_count_param as usize].1 as i128,
            steps,
        ) {
            return Err(READ_COUNTED);
        }
    }
    Ok(())
}

/// The tokens that the unit has as one of several cards, if `f` says that they are tokens of the
/// step: `step - c - own >= 0`, where `own` counts the unit's items.
fn find_card_tokens(items: &AffineData, f: &AssertData) -> (r: Option<CardTokensData>) {
    let AssertData::AllHold { rank: 0, conclusion, .. } = f else {
        return None;
    };
    let ts = &conclusion.linear.terms;
    if items.linear.terms.len() != 1 || ts.len() != 2 || ts[0].0 != 1 || ts[1].0 != -1
        || conclusion.linear.constant > 0 || conclusion.linear.constant == i64::MIN {
        return None;
    }
    match (&items.linear.terms[0].1, &ts[0].1, &ts[1].1) {
        (VarData::Param(n), VarData::Param(step), VarData::Param(own)) if n.0 == own.0 => {
            let x = CardTokensData {
                c: -conclusion.linear.constant,
                own: ParamIx(own.0),
                step: ParamIx(step.0),
            };
            if check_same_fact(f, &rows_fact_data(x, false)) || check_same_fact(
                f,
                &rows_fact_data(x, true),
            ) {
                Some(x)
            } else {
                None
            }
        },
        _ => None,
    }
}

/// The table that the first of the guards `gs` loads: its buffer and its first entry.
fn first_table(gs: &[AffineData]) -> (r: Option<TableAt>) {
    if gs.is_empty() || gs[0].words.is_empty() {
        return None;
    }
    let w = &gs[0].words[0].1;
    Some(TableAt { buf: w.buffer.0, at: w.index.constant })
}

/// Whether the guards of the fact `f` load another table first than `starts`. A card has tables of
/// its own beside the step's, with the starts and the lengths cut to its tokens: what a fact says
/// by those is of no use to a read that finds its request in the step's.
fn is_of_other_table(f: &AssertData, starts: &Option<TableAt>) -> (r: bool) {
    let AssertData::AllHold { guards, .. } = f else {
        return false;
    };
    match (first_table(guards.as_slice()), starts) {
        (Some(a), Some(b)) => a.buf != b.buf || a.at != b.at,
        _ => false,
    }
}

/// The facts of the unit as a card says them, said as the step's, for a read that finds its request
/// in the table `starts`: each about the card's tokens with `t - c` for the token, over all tokens
/// of the step; the others as they are.
fn facts_as_step(
    pre: &[AssertData],
    starts: Option<TableAt>,
    x: CardTokensData,
    steps: &mut u64,
) -> (r: Vec<AssertData>) {
    let mut out: Vec<AssertData> = Vec::new();
    let mut i: usize = 0;
    while i < pre.len()
        decreases pre@.len() - i,
    {
        *steps = steps.saturating_add(1);
        if !is_of_other_table(&pre[i], &starts) {
            out.push(
                match say_fact(&pre[i], x) {
                    Some(f) => f,
                    None => pre[i].clone(),
                },
            );
        }
        i += 1;
    }
    out
}

/// `check_block_names` of a unit that has the tokens of one card: the read is looked for as the
/// step's, over all of its tokens. The table that counts the closed blocks is the card's own, so
/// the contract declares it from the card's first token on, for as many as the card may have.
/// `none`: why it is no such read as it stands.
fn check_card_block_names(
    f: &FrameData,
    k: &ContractData,
    on: (&PortData, &TargetData),
    none: &'static str,
    steps: &mut u64,
) -> (r: Result<(), &'static str>)
    requires
        k.events@.len() > 0,
{
    let (q, t) = on;
    let pre = &k.events[0].int_pre;
    let mut cause = none;
    for i in 0..pre.len()
        invariant
            *pre == k.events@[0].int_pre && k.events@.len() > 0,
    {
        if let Some(x) = find_card_tokens(&k.items, &pre[i]) {
            let said = say_as_step(&q.view, t, &q.view.guards, x);
            let terms = (move_affine(&q.members, x.c), move_pin(&q.pin, x.c));
            if let (Some((view, name)), (Some(members), Some(pin))) = (said, terms) {
                let port = PortData { view, members, zero: Vec::new(), mirror: None, pin };
                let items = AffineData {
                    linear: parameter_plus_data(x.step, 0),
                    words: Vec::new(),
                };
                match find_read(
                    &port,
                    &items,
                    &facts_as_step(pre.as_slice(), first_table(q.view.guards.as_slice()), x, steps),
                    &f.params,
                    steps,
                ) {
                    Ok(y) => return check_card_read_named(f, k, (&name.index, x), &y, steps),
                    Err(why) => cause = why,
                }
            }
        }
    }
    Err(cause)
}

/// `check_read_named` of a read said as the step's, whose count lies in a table of the card's own.
fn check_card_read_named(
    f: &FrameData,
    k: &ContractData,
    on: (&AffineData, CardTokensData),
    y: &PagedReadData,
    steps: &mut u64,
) -> (r: Result<(), &'static str>) {
    let (index, x) = on;
    if !check_named_as_counted(&y.ends, index) {
        return Err(READ_BLOCK);
    }
    if let Some(w) = &y.ends {
        let at = match w.closed.at.checked_add(x.c) {
            Some(at) => at,
            None => return Err(READ_COUNTED),
        };
        let own = TableAt { buf: w.closed.buf, at };
        if x.own.0 >= f.params.len() as u64 || !check_table_read(
            &k.events,
            own,
            f.params[x.own.0 as usize].1 as i128,
            steps,
        ) {
            return Err(READ_COUNTED);
        }
    }
    Ok(())
}

/// **A paged read's name goes with what it counts**: where a member is a block of closed positions
/// the name is the position that ends it, of the length that the facts have, and the contract
/// declares that it reads the count. No proof here rests on it. The run's own rule on names would
/// refuse such a step; a plan whose contract mixes two block lengths is refused as the server
/// opens.
///
/// A port that has the blocks from before the step alone (`before_record::counts_before`) ends at
/// the request's older length, so it is no read of this kind. Here it is asked for a name of the
/// length that its own guard says, where a window's has one position a member; what its count is,
/// the key rule asks (`counted_rows::word_said`).
///
/// Why the contract has to declare that it reads `closed[t]` and not that it reads such a count: a
/// whole read ends by `closed[t]` itself, so its kernel cannot do without the word. The port from
/// before the step ends by the lengths and the starts, and the count beside them is for the names
/// alone; a kernel may take it for a fact and never load it.
pub fn check_block_names(
    f: &FrameData,
    k: &ContractData,
    b: &BindingData,
    p: usize,
    steps: &mut u64,
) -> (r: Result<(), &'static str>)
    requires
        p < k.inputs@.len() && p < b.inputs@.len() && k.events@.len() > 0,
{
    let (q, t) = (&k.inputs[p], &b.inputs[p]);
    if q.pin.is_none() || q.view.guards.len() != 5 {
        return Ok(());
    }
    if let Some(block) = find_member_block(&q.view, &q.members) {
        return if find_block_size(&t.index) == Some(block) || block == 1 && from_token_word_x(
            &t.index,
        ) {
            Ok(())
        } else {
            Err(READ_BLOCK)
        };
    }
    let x = match find_read(q, &k.items, &k.events[0].int_pre, &f.params, steps) {
        Ok(x) => x,
        // A name by the ends of blocks is of such a read alone: without the facts that say what a
        // block is, the count may leave a closed one out and still have its points.
        Err(cause) => return if check_by_blocks(&t.index) {
            check_card_block_names(f, k, (q, t), cause, steps)
        } else {
            Ok(())
        },
    };
    check_read_named(f, k, &t.index, &x, steps)
}

} // verus!
