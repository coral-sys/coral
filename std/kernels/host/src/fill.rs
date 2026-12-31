//! **The host fill kernel**: the host's copy of one block of bytes, from a record's inbox (or the
//! table update's run) into a staging slot. Its unit is the plan's own contract, which
//! `fill_unit_of` accepted: the copy form (`copy_form`), a launch that names no peer, and after it
//! only word pairs (`words_equal`'s form) and its count's lower bound, as the copy check lets a
//! host copy state (`host_copy_ok`). A run is one memory copy of the source into the slot.
//!
//! What a run needs beyond the form is the runner's to show, per record (`fill_binds`): the
//! launch's three words under the record's arguments are the source's first byte, the slot's first
//! byte and the length; the two lengths are equal and at least 1, so a run of length 0 or less is
//! refused there, by name; the two ranges share no byte; and every count fact the unit states holds
//! under the arguments.
use coral_plan_devices::copy::check_copy_form;
use coral_plan_devices::copy::check_counts_fact;
use coral_plan_devices::copy::host::check_pair_shape;
use coral_plan_ir::data::ContractData;
use coral_graph_ir::data::RegisteredSpec;
use coral_plan_ir::plugin::codec::CodecList;
use coral_graph_ir::plugin::op::OpList;
use coral_plan_devices::copy::host::check_host_frame;
use coral_plan_ir::data::{ArgData, AssertData, FrameData, LinearData, VarData};
use coral_runtime_plugin::plugin::backend::{
    Backend, DevRange, HostKernel, HostKernelIn, InvocationFrame,
};
use coral_runtime_plugin::plugin::fill::FillSlot;
use coral_runtime_plugin::plugin::host_sources::LiveHostSlice;
use coral_runtime_plugin::plugin::resolve::{base_value, eval_flat, param_value};
use coral_plan_ir::ids::BufferIx;
use coral_spec::execution::memory::{Addr, Args, Mem};
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use {
    coral_plan_analysis::bytes_apart::Place,
    coral_plan_devices::copy::host::{
        ends_of, host_facts, lemma_copy_slots, lemma_counts_den, lemma_host_facts, lemma_pair_ok,
        pair_ok, pair_shape,
    },
    coral_plan_ir::facts::{const_linear, lemma_event_den, pair_den, word_d0_den},
    coral_plan_devices::copy::meets::plan::lemma_plan_copy_meets,
    coral_plan_devices::copy::meets::run::{
        CopyRun, block_at, copy_words, lemma_block_words, lemma_byte_copy_run,
        lemma_copy_footprint, lemma_copy_touches, lemma_no_shift, slot_word,
    },
    coral_plan_devices::copy::meets::{
        CopyMove, form_names, lemma_form_move, same_byte, shift_val,
    },
    coral_plan_analysis::span::place_within,
    coral_plan_devices::copy::{
        block_first, copy_form, counts_fact, lemma_form_no_body, ports_inside,
    },
    coral_plan_ir::data::{LaunchData, asserts_den},
    coral_plan_devices::devices::lemma_contract_den,
    coral_plan_analysis::ranges::{params_in, within},
    coral_runtime_plugin::plugin::backend::{SlotView, frame_args, param_of},
    coral_plan_analysis::room::at_box,
    coral_spec::model::eval::{Sem, Tensor, no_codecs},
    coral_spec::execution::kernel_contract::{
        ArgSlot, KernelContract, Launch, UnitEvent, ints_hold, meets, views_footprint,
        views_write_bytes,
    },
    coral_spec::execution::run::{
        Sent, SlotWord, dims_eval, event_writes_buffer, received, slot_word_valid, slot_words_valid,
    },
    coral_spec::execution::memory::*,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::holds_at;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::memory::*;

verus! {

/// **A unit of the fill kernel**: the plan's contract that `fill_unit_of` accepted in the plan's
/// frame, ghost, and what `bind` reads at a record: the frame's parameter ranges, the two buffers,
/// the launch's three forms (the block's first byte, the moved first byte, the length) and the
/// conclusions of the count facts. Only `fill_unit_of` makes one (`unit_ok`, its type invariant).
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "the contract and the frame are read by specifications"))]
pub struct FillUnit {
    c: Ghost<ContractData>,
    f: Ghost<FrameData>,
    params: Vec<(i64, i64)>,
    src: u64,
    dst: u64,
    first: LinearData,
    moved: LinearData,
    len: LinearData,
    counts: Vec<(usize, LinearData)>,
}

impl FillUnit {
    /// The plan's contract.
    pub closed spec fn contract(self) -> ContractData {
        self.c@
    }

    /// The plan's frame.
    pub closed spec fn frame(self) -> FrameData {
        self.f@
    }

    /// **What `fill_unit_of` checked**: the form, the plan verifier in the frame, and the exec part
    /// is the contract's and the frame's.
    #[verifier::type_invariant]
    closed spec fn unit_ok(self) -> bool {
        let c = self.c@;
        let e = c.events@[0];
        let l = e.launches@[0];
        &&& fill_form(c) && ports_inside(self.f@, c) && host_facts(self.f@, c)
        &&& self.params@ == self.f@.params@
        &&& l.args@.len() == 3
        &&& l.args@[0] matches ArgData::Ptr { buffer, offset } && buffer.0 == self.src
            && offset.words@.len() == 0 && offset.linear.den() == self.first.den()
        &&& l.args@[1] matches ArgData::Ptr { buffer, offset } && buffer.0 == self.dst
            && offset.words@.len() == 0 && offset.linear.den() == self.moved.den()
        &&& l.args@[2] matches ArgData::Scalar { value, width } && width == 8 && value.words@.len()
            == 0 && value.linear.den() == self.len.den()
        &&& forall|i: int|
            0 <= i < e.int_post@.len() && param_fact(#[trigger] e.int_post@[i]) ==> exists|j: int|
                0 <= j < self.counts@.len() && self.counts@[j].0 == i
                    && #[trigger] self.counts@[j].1.den()
                    == e.int_post@[i]->AllHold_conclusion.linear.den()
    }
}

/// **The fill's form**: the copy form, a launch that names no peer, and after it only word pairs
/// and its count's lower bound.
pub closed spec fn fill_form(c: ContractData) -> bool {
    &&& copy_form(c)
    &&& c.events@.len() >= 1 && c.events@[0].launches@.len() >= 1 && c.events@[0].reads@.len() >= 1
    &&& c.events@[0].reads@[0].bounds@.len() >= 1
    &&& c.events@[0].launches@[0].peer is None && c.events@[0].launches@[0].comm is None
    &&& c.outputs@.len() <= u64::MAX
    &&& forall|i: int|
        0 <= i < c.events@[0].int_post@.len() ==> pair_shape(#[trigger] c.events@[0].int_post@[i])
            || counts_fact(c.events@[0].int_post@[i], c.events@[0].reads@[0])
}

/// Why a contract is no fill's.
pub fn fill_not_copy() -> &'static str {
    "a host unit with no body is no copy (the copy form), or its launch names a peer or a communicator"
}

/// Why a fill's fact is refused.
pub fn fill_bad_fact() -> &'static str {
    "a host fill states a fact that is no word pair and no lower bound of its count"
}

/// Fact `a` reads parameters only: an `AllHold` of rank 0, no bound, no guard and no word (a
/// count's lower bound is one).
pub closed spec fn param_fact(a: AssertData) -> bool {
    a matches AssertData::AllHold { rank, bounds, guards, conclusion } && rank == 0 && bounds@.len()
        == 0 && guards@.len() == 0 && conclusion.words@.len() == 0
}

/// Why a fill is refused in its plan's frame.
pub fn fill_not_in_frame() -> &'static str {
    "a host fill's leaves do not lie inside its block, or a fact after it is no pair or count bound it makes true, in its plan's frame"
}

/// A linear form's copy.
fn copy_linear(l: &LinearData) -> (r: LinearData)
    ensures
        r.den() == l.den(),
{
    let mut terms: Vec<(i64, VarData)> = Vec::new();
    let mut i: usize = 0;
    while i < l.terms.len()
        invariant
            i <= l.terms@.len(),
            terms@.len() == i,
            forall|x: int|
                0 <= x < i ==> (#[trigger] terms@[x]).0 == l.terms@[x].0 && terms@[x].1.den()
                    == l.terms@[x].1.den(),
        decreases l.terms@.len() - i,
    {
        let v = match &l.terms[i].1 {
            VarData::Dim(d) => VarData::Dim(*d),
            VarData::Param(p) => VarData::Param(*p),
            VarData::ItemDiv(m) => VarData::ItemDiv(*m),
            VarData::ItemMod(m) => VarData::ItemMod(*m),
        };
        terms.push((l.terms[i].0, v));
        i += 1;
    }
    let mut strides: Vec<(u64, u64)> = Vec::new();
    let mut k: usize = 0;
    while k < l.stride_terms.len()
        invariant
            k <= l.stride_terms@.len(),
            strides@ == l.stride_terms@.subrange(0, k as int),
        decreases l.stride_terms@.len() - k,
    {
        strides.push(l.stride_terms[k]);
        k += 1;
        proof {
            assert(strides@ =~= l.stride_terms@.subrange(0, k as int));
        }
    }
    let r = LinearData { constant: l.constant, terms, stride_terms: strides };
    proof {
        assert(r.den().terms =~= l.den().terms);
        assert(strides@ =~= l.stride_terms@);
        assert(r.den().stride_terms =~= l.den().stride_terms);
    }
    r
}

/// A list of ranges' copy.
fn copy_ranges(ps: &[(i64, i64)]) -> (r: Vec<(i64, i64)>)
    ensures
        r@ == ps@,
{
    let mut r: Vec<(i64, i64)> = Vec::new();
    let mut i: usize = 0;
    while i < ps.len()
        invariant
            i <= ps@.len(),
            r@ == ps@.subrange(0, i as int),
        decreases ps@.len() - i,
    {
        r.push(ps[i]);
        i += 1;
        proof {
            assert(r@ =~= ps@.subrange(0, i as int));
        }
    }
    proof {
        assert(r@ =~= ps@);
    }
    r
}

/// One more parameter-only fact, `i`, kept at the end of the list: every one up to `i` is kept.
proof fn lemma_counts_push(
    fs: Seq<AssertData>,
    before: Seq<(usize, LinearData)>,
    after: Seq<(usize, LinearData)>,
    i: int,
)
    requires
        0 <= i < fs.len(),
        after.len() == before.len() + 1,
        forall|j: int| 0 <= j < before.len() ==> after[j] == before[j],
        after.last().0 == i && after.last().1.den() == fs[i]->AllHold_conclusion.linear.den(),
        forall|x: int|
            0 <= x < i && param_fact(#[trigger] fs[x]) ==> exists|j: int|
                0 <= j < before.len() && before[j].0 == x && #[trigger] before[j].1.den()
                    == fs[x]->AllHold_conclusion.linear.den(),
    ensures
        forall|x: int|
            0 <= x < i + 1 && param_fact(#[trigger] fs[x]) ==> exists|j: int|
                0 <= j < after.len() && after[j].0 == x && #[trigger] after[j].1.den()
                    == fs[x]->AllHold_conclusion.linear.den(),
{
    assert forall|x: int| 0 <= x < i + 1 && param_fact(#[trigger] fs[x]) implies exists|j: int|
        0 <= j < after.len() && after[j].0 == x && #[trigger] after[j].1.den()
            == fs[x]->AllHold_conclusion.linear.den() by {
        if x < i {
            let j = choose|j: int|
                0 <= j < before.len() && before[j].0 == x && #[trigger] before[j].1.den()
                    == fs[x]->AllHold_conclusion.linear.den();
            assert(after[j] == before[j]);
        } else {
            assert(after[before.len() as int].1.den() == fs[x]->AllHold_conclusion.linear.den());
        }
    }
}

/// **The unit a plan's contract describes in the plan's frame `f`, if it is a fill**; `Err(cause)`
/// otherwise, so a host unit nobody proved is refused by name at open.
pub fn fill_unit_of(c: &ContractData, f: &FrameData) -> (r: Result<FillUnit, &'static str>)
    ensures
        r matches Ok(u) ==> u.contract() == *c && u.frame() == *f && fill_form(*c),
{
    check_fill_form(c)?;
    let mut steps: u64 = 0;
    if !check_host_frame(f, c, &mut steps) {
        return Err(fill_not_in_frame());
    }
    let l = &c.events[0].launches[0];
    if l.args.len() != 3 {
        return Err(fill_not_copy());
    }
    let (src, first) = match &l.args[0] {
        ArgData::Ptr { buffer, offset } if offset.words.is_empty() => (
            buffer.0,
            copy_linear(&offset.linear),
        ),
        _ => return Err(fill_not_copy()),
    };
    let (dst, moved) = match &l.args[1] {
        ArgData::Ptr { buffer, offset } if offset.words.is_empty() => (
            buffer.0,
            copy_linear(&offset.linear),
        ),
        _ => return Err(fill_not_copy()),
    };
    let len = match &l.args[2] {
        ArgData::Scalar { value, width } if *width == 8 && value.words.is_empty() => copy_linear(
            &value.linear,
        ),
        _ => return Err(fill_not_copy()),
    };
    let e = &c.events[0];
    let fs = &e.int_post;
    let mut counts: Vec<(usize, LinearData)> = Vec::new();
    let mut i: usize = 0;
    while i < fs.len()
        invariant
            c.events@.len() >= 1,
            *e == c.events@[0],
            *fs == e.int_post,
            e.reads@.len() >= 1 && e.reads@[0].bounds@.len() >= 1,
            i <= fs@.len(),
            forall|x: int|
                0 <= x < i && param_fact(#[trigger] fs@[x]) ==> exists|j: int|
                    0 <= j < counts@.len() && counts@[j].0 == x && #[trigger] counts@[j].1.den()
                        == fs@[x]->AllHold_conclusion.linear.den(),
        decreases fs@.len() - i,
    {
        if let AssertData::AllHold { rank, bounds, guards, conclusion } = &fs[i] {
            if *rank == 0 && bounds.is_empty() && guards.is_empty() && conclusion.words.is_empty() {
                let ghost before = counts@;
                counts.push((i, copy_linear(&conclusion.linear)));
                proof {
                    lemma_counts_push(fs@, before, counts@, i as int);
                }
            }
        }
        i += 1;
    }
    let params = copy_ranges(&f.params);
    proof {
        let l = c.events@[0].launches@[0];
        assert(fill_form(*c));
        assert(ports_inside(*f, *c) && host_facts(*f, *c));
        assert(params@ == f.params@);
        assert(l.args@.len() == 3);
        assert(l.args@[0] matches ArgData::Ptr { buffer, offset } && buffer.0 == src
            && offset.words@.len() == 0 && offset.linear.den() == first.den());
        assert(l.args@[1] matches ArgData::Ptr { buffer, offset } && buffer.0 == dst
            && offset.words@.len() == 0 && offset.linear.den() == moved.den());
        assert(l.args@[2] matches ArgData::Scalar { value, width } && width == 8
            && value.words@.len() == 0 && value.linear.den() == len.den());
        let ee = c.events@[0];
        assert(fs@ == ee.int_post@);
        assert forall|i: int|
            0 <= i < ee.int_post@.len() && param_fact(#[trigger] ee.int_post@[i]) implies exists|
            j: int,
        |
            0 <= j < counts@.len() && counts@[j].0 == i && #[trigger] counts@[j].1.den()
                == ee.int_post@[i]->AllHold_conclusion.linear.den() by {
            assert(param_fact(fs@[i]));
        }
    }
    proof {
        let w = FillUnit {
            c: Ghost(*c),
            f: Ghost(*f),
            params,
            src,
            dst,
            first,
            moved,
            len,
            counts,
        };
        assert(w.c@ == *c && w.f@ == *f && w.params@ == params@ && w.counts@ == counts@ && w.src
            == src && w.dst == dst);
        assert(w.first.den() == first.den() && w.moved.den() == moved.den() && w.len.den()
            == len.den());
        assert(w.unit_ok());
    }
    let u = FillUnit { c: Ghost(*c), f: Ghost(*f), params, src, dst, first, moved, len, counts };
    Ok(u)
}

/// **The fill's form, decided**: `Err(cause)` otherwise.
fn check_fill_form(c: &ContractData) -> (r: Result<(), &'static str>)
    ensures
        r is Ok ==> fill_form(*c),
{
    if check_copy_form(c).is_err() {
        return Err(fill_not_copy());
    }
    if c.events.is_empty() || c.events[0].launches.is_empty() || c.events[0].reads.is_empty()
        || c.events[0].reads[0].bounds.is_empty() || c.events[0].launches[0].peer.is_some()
        || c.events[0].launches[0].comm.is_some() {
        return Err(fill_not_copy());
    }
    if c.outputs.len() as u128 > u64::MAX as u128 {
        return Err(fill_not_copy());
    }
    let e = &c.events[0];
    let fs = &e.int_post;
    let mut i: usize = 0;
    while i < fs.len()
        invariant
            c.events@.len() >= 1,
            *e == c.events@[0],
            *fs == e.int_post,
            e.reads@.len() >= 1 && e.reads@[0].bounds@.len() >= 1,
            c.outputs@.len() <= u64::MAX,
            i <= fs@.len(),
            forall|x: int|
                0 <= x < i ==> pair_shape(#[trigger] fs@[x]) || counts_fact(fs@[x], e.reads@[0]),
        decreases fs@.len() - i,
    {
        if !check_pair_shape(&fs[i]) && !check_counts_fact(&fs[i], &e.reads[0]) {
            return Err(fill_bad_fact());
        }
        i += 1;
    }
    Ok(())
}

// ---------------------------------------------------------------- The call
/// The three words a fill's launch receives at a run from `src` into `dst`: the two first bytes and
/// the length.
// verus-lint: allow(no-new-open-spec): the words the runner records (`sent`); the host log compares them
pub open spec fn fill_words(src: DevRange, dst: DevRange) -> Seq<SlotWord> {
    seq![
        SlotWord::Ptr(Some(src.addr())),
        SlotWord::Ptr(Some(dst.addr())),
        SlotWord::Scalar(Some(src.len() as int), 8),
    ]
}

/// A memory nobody reads: the fill's words load none.
// verus-lint: allow(no-new-open-spec): names one fixed memory; `fill_binds` evaluates the words there
pub open spec fn no_mem() -> Mem {
    arbitrary()
}

/// A launch whose slots load no word receives the same words at every memory.
pub proof fn lemma_received_free(l: Launch, args: Args, m: Mem)
    requires
        forall|k: int|
            0 <= k < l.slots.len() ==> match #[trigger] l.slots[k] {
                ArgSlot::Ptr { offset, .. } => offset.words.len() == 0,
                ArgSlot::Scalar { value, .. } => value.words.len() == 0,
                ArgSlot::Null => true,
            },
    ensures
        received(l, args, m) == received(l, args, no_mem()),
{
    reveal(received);
    let (r, s) = (received(l, args, m), received(l, args, no_mem()));
    assert forall|k: int| 0 <= k < l.slots.len() implies r[k] == s[k] by {
        match l.slots[k] {
            ArgSlot::Ptr { offset, .. } => lemma_affine_no_words(
                m,
                no_mem(),
                args,
                Seq::empty(),
                offset,
            ),
            ArgSlot::Scalar { value, .. } => lemma_affine_no_words(
                m,
                no_mem(),
                args,
                Seq::empty(),
                value,
            ),
            ArgSlot::Null => {},
        }
    }
    assert(r =~= s);
}

/// **A fill's launch receives `fill_words` at every memory**, when it does at the memory nobody
/// reads.
pub proof fn lemma_fill_received(c: ContractData, args: Args, src: DevRange, dst: DevRange, m: Mem)
    requires
        fill_form(c),
        received(c.den().events[0].launches[0], args, no_mem()) == fill_words(src, dst),
    ensures
        c.den().events.len() == 1 && c.den().events[0].launches.len() == 1,
        c.den().events[0].launches[0].grid.len() == 0 && c.den().events[0].launches[0].block.len()
            == 0,
        c.den().events[0].launches[0].comm is None,
        received(c.den().events[0].launches[0], args, m) == fill_words(src, dst),
{
    lemma_copy_slots(c);
    let l = c.den().events[0].launches[0];
    assert forall|k: int| 0 <= k < l.slots.len() implies match #[trigger] l.slots[k] {
        ArgSlot::Ptr { offset, .. } => offset.words.len() == 0,
        ArgSlot::Scalar { value, .. } => value.words.len() == 0,
        ArgSlot::Null => true,
    } by {
        assert(k == 0 || k == 1 || k == 2);
    }
    lemma_received_free(l, args, m);
    lemma_contract_den(c);
    lemma_event_den(c.events@[0]);
    reveal(LaunchData::den);
}

/// **The fill's words fit**: two addresses inside a 64-bit space and a length below 2^63.
pub proof fn lemma_fill_words_ok(src: DevRange, dst: DevRange)
    requires
        0 <= src.addr().offset < 0x1_0000_0000_0000_0000,
        0 <= dst.addr().offset < 0x1_0000_0000_0000_0000,
        src.len() < 0x8000_0000_0000_0000,
    ensures
        slot_words_valid(fill_words(src, dst)),
{
    reveal(slot_word_valid);
    reveal(slot_words_valid);
    let ws = fill_words(src, dst);
    assert forall|k: int| 0 <= k < ws.len() implies #[trigger] slot_word_valid(ws[k]) by {
        assert(slot_word_valid(ws[0]) && slot_word_valid(ws[1]) && slot_word_valid(ws[2]));
    }
}

// ---------------------------------------------------------------- Where a run fits
/// Every count fact unit `c` states holds under `args`: it reads no memory, so at any.
#[verifier::opaque]
pub open spec fn counts_hold(c: ContractData, args: Args) -> bool {
    forall|i: int|
        0 <= i < c.events@[0].int_post@.len() && counts_fact(
            #[trigger] c.events@[0].int_post@[i],
            c.events@[0].reads@[0],
        ) ==> holds(
            no_codecs(),
            no_mem(),
            args,
            IMap::empty(),
            c.events@[0].int_post@[i].den(),
            IMap::empty(),
        )
}

/// **A fill runs from `src` into `dst` under `args`**: its form; the plan verifier in some frame
/// whose parameter ranges hold `args` (its ports inside the moved block, its facts its own pairs
/// and count bounds); its launch's words are the two first bytes and the length; the two lengths
/// are equal, at least 1 and below 2^63, the first bytes inside a 64-bit space; the two ranges
/// share no byte; and its count facts hold under `args`. A length of 0 or less fails here, so
/// whoever tests it refuses the unit by name.
#[verifier::opaque]
pub open spec fn fill_binds(c: ContractData, args: Args, src: DevRange, dst: DevRange) -> bool {
    &&& fill_form(c)
    &&& exists|f: FrameData| #[trigger]
        ports_inside(f, c) && host_facts(f, c) && params_in(args, f.params@)
    &&& received(c.den().events[0].launches[0], args, no_mem()) == fill_words(src, dst)
    &&& src.len() == dst.len() && 1 <= src.len() < 0x8000_0000_0000_0000
    &&& 0 <= src.addr().offset < 0x1_0000_0000_0000_0000 && 0 <= dst.addr().offset
        < 0x1_0000_0000_0000_0000
    &&& src.addrs().disjoint(dst.addrs())
    &&& counts_hold(c, args)
}

/// **A run of the fill from `from` left the slot `after`**: the slot holds the source's bytes.
// verus-lint: allow(bytes): the source is host bytes, as the trait's `runs` takes them
// verus-lint: allow(no-new-open-spec): what a run leaves, the runner's evidence; one equality
pub open spec fn fill_runs(from: Seq<u8>, after: SlotView) -> bool {
    after.bytes == from
}

/// A count fact holds at every memory when it does at the memory nobody reads.
pub proof fn lemma_count_holds(c: ContractData, args: Args, i: int, m: Mem)
    requires
        counts_hold(c, args),
        0 <= i < c.events@[0].int_post@.len(),
        counts_fact(c.events@[0].int_post@[i], c.events@[0].reads@[0]),
    ensures
        holds(no_codecs(), m, args, IMap::empty(), c.events@[0].int_post@[i].den(), IMap::empty()),
{
    reveal(counts_hold);
    let a = c.events@[0].int_post@[i];
    lemma_counts_den(a, c.events@[0].reads@[0]);
    let d = a.den();
    let (rank, bounds, guards, conclusion) = (
        d->AllHold_rank,
        d->AllHold_bounds,
        d->AllHold_guards,
        d->AllHold_conclusion,
    );
    assert forall|pt: Point| #[trigger] in_box(args, pt, rank, bounds) implies guards_defined(
        m,
        args,
        pt,
        guards,
    ) && (guards_hold(m, args, pt, guards) ==> match eval_affine(m, args, pt, conclusion) {
        Some(v) => v >= 0,
        None => false,
    }) by {
        assert(in_box(args, pt, rank, bounds));
        lemma_affine_no_words(m, no_mem(), args, pt, conclusion);
    }
}

// ---------------------------------------------------------------- A run meets the contract
/// One run of a fill as its event shows it: the memory before and after, the source's first byte,
/// the slot's, and the length.
pub ghost struct FillRun {
    /// The memory before.
    pub m0: Mem,
    /// The memory after.
    pub m1: Mem,
    /// The source's first byte.
    pub s: Addr,
    /// The slot's first byte.
    pub d: Addr,
    /// The bytes copied.
    pub n: nat,
}

/// The bytes after a fill: each of the `n` bytes from `d` holds the byte from `s`, and the source
/// is as it was.
#[verifier::opaque]
pub open spec fn copied(m0: Mem, m1: Mem, s: Addr, d: Addr, n: nat) -> bool {
    forall|i: int|
        0 <= i < n ==> m0.bytes.contains_key(#[trigger] addr_plus(s, i)) && m1.bytes.contains_key(
            addr_plus(d, i),
        ) && m1.bytes[addr_plus(d, i)] == m0.bytes[addr_plus(s, i)] && m1.bytes.contains_key(
            addr_plus(s, i),
        ) && m1.bytes[addr_plus(s, i)] == m0.bytes[addr_plus(s, i)]
}

/// The word of buffer `b` at point `pt` reads the 4 bytes from `a`, and they are those from `a2` in
/// `m`.
proof fn lemma_word_reads(m: Mem, args: Args, pt: Point, b: BufferIx, a: Addr, a2: Addr)
    requires
        word_addr(args, pt, word_d0_den(b)) == Some(a),
        same_4_bytes(m, a, a2),
    ensures
        word_value(m, args, pt, word_d0_den(b)) == Some(
            decode_word(WordKind::I32, Seq::new(4, |t: int| m.bytes[addr_plus(a2, t)])),
        ),
{
    reveal(same_4_bytes);
    assert forall|t: int| 0 <= t < 4 implies #[trigger] m.bytes.contains_key(addr_plus(a, t))
        && m.bytes[addr_plus(a, t)] == m.bytes[addr_plus(a2, t)] by {
        if t == 0 {
        } else if t == 1 {
        } else if t == 2 {
        } else {
        }
    }
    assert(Seq::new(4, |t: int| m.bytes[addr_plus(a, t)]) =~= Seq::new(
        4,
        |t: int| m.bytes[addr_plus(a2, t)],
    ));
}

/// The 4 bytes from `a` are initialized and equal to the 4 from `a2`, which are initialized too.
#[verifier::opaque]
spec fn same_4_bytes(m: Mem, a: Addr, a2: Addr) -> bool {
    &&& m.bytes.contains_key(addr_plus(a, 0)) && m.bytes.contains_key(addr_plus(a2, 0))
        && m.bytes[addr_plus(a, 0)] == m.bytes[addr_plus(a2, 0)]
    &&& m.bytes.contains_key(addr_plus(a, 1)) && m.bytes.contains_key(addr_plus(a2, 1))
        && m.bytes[addr_plus(a, 1)] == m.bytes[addr_plus(a2, 1)]
    &&& m.bytes.contains_key(addr_plus(a, 2)) && m.bytes.contains_key(addr_plus(a2, 2))
        && m.bytes[addr_plus(a, 2)] == m.bytes[addr_plus(a2, 2)]
    &&& m.bytes.contains_key(addr_plus(a, 3)) && m.bytes.contains_key(addr_plus(a2, 3))
        && m.bytes[addr_plus(a, 3)] == m.bytes[addr_plus(a2, 3)]
}

/// The word index `1 * d0` at a point of one coordinate is that coordinate.
proof fn lemma_d0_value(args: Args, pt: Point, b: BufferIx)
    requires
        pt.len() == 1,
    ensures
        eval_linear(args, pt, word_d0_den(b).index) == Some(pt[0]),
{
    let l = word_d0_den(b).index;
    let ts = l.terms;
    let q = pt[0];
    assert(ts.len() == 1 && ts[0] == (1int, Var::Dim(DimId(0))));
    assert(var_val(args, pt, Var::Dim(DimId(0))) == Some(q));
    assert(sum_terms(args, pt, ts, 0) == Some(0int));
    assert(sum_terms(args, pt, ts, 1) == (match (
        sum_terms(args, pt, ts, 0),
        var_val(args, pt, ts[0].1),
    ) {
        (Some(r), Some(v)) => Some(r + ts[0].0 * v),
        _ => None,
    }));
    vstd::arithmetic::mul::lemma_mul_basics(q);
    assert(sum_terms(args, pt, ts, 1) == Some(q));
    assert(sum_strides(args, pt, l.stride_terms, 0) == Some(0int));
}

/// Two words of one value: their pair's conclusion, the one less the other, is 0.
proof fn lemma_pair_sum(m: Mem, args: Args, pt: Point, x: BufferIx, y: BufferIx)
    requires
        word_value(m, args, pt, word_d0_den(x)) is Some,
        word_value(m, args, pt, word_d0_den(x)) == word_value(m, args, pt, word_d0_den(y)),
    ensures
        eval_affine(m, args, pt, pair_den(x, y, 0)->AllHold_conclusion) == Some(0int),
{
    let conc = pair_den(x, y, 0)->AllHold_conclusion;
    let ws = conc.words;
    assert(ws.len() == 2);
    assert(ws[0] == (1int, word_d0_den(x)) && ws[1] == (-1int, word_d0_den(y)));
    let v = word_value(m, args, pt, word_d0_den(x))->Some_0;
    assert(sum_words(m, args, pt, ws, 0) == Some(0int));
    assert(sum_words(m, args, pt, ws, 1) == (match (
        sum_words(m, args, pt, ws, 0),
        word_value(m, args, pt, ws[0].1),
    ) {
        (Some(r), Some(t)) => Some(r + ws[0].0 * t),
        _ => None,
    }));
    vstd::arithmetic::mul::lemma_mul_basics(v);
    assert(ws[1].0 == -1);
    vstd::arithmetic::mul::lemma_mul_unary_negation(1, v);
    assert(sum_words(m, args, pt, ws, 1) == Some(v));
    assert(sum_words(m, args, pt, ws, 2) == (match (
        sum_words(m, args, pt, ws, 1),
        word_value(m, args, pt, ws[1].1),
    ) {
        (Some(r), Some(t)) => Some(r + ws[1].0 * t),
        _ => None,
    }));
    assert(sum_words(m, args, pt, ws, 2) == Some(0int));
    assert(eval_linear(args, pt, conc.linear) == Some(0int));
}

/// A word pair's two words and its bound.
pub ghost struct PairAt {
    /// The first word's buffer.
    pub x: BufferIx,
    /// The second word's buffer.
    pub y: BufferIx,
    /// The bound: words `0` to `n`.
    pub n: int,
}

/// **A pair's first word lies inside the read block**, at one point of its box: from the plan
/// verifier (`place_within`).
proof fn lemma_word_inside(c: ContractData, f: FrameData, args: Args, pr: PairAt, pt: Point)
    requires
        place_within(
            f.params@,
            block_first(c.events@[0].reads@[0]),
            c.events@[0].reads@[0].bounds@[0].den(),
            c.events@[0].reads@[0].cells@[0].width as int,
            Place {
                buf: pr.x,
                l: word_d0_den(pr.x).index,
                bs: seq![const_linear(pr.n)],
                k: 4,
                w: 4,
            },
        ),
        params_in(args, f.params@),
        in_box(args, pt, 1, seq![const_linear(pr.n)]),
    ensures
        eval_linear(args, pt, block_first(c.events@[0].reads@[0])) matches Some(lo) && eval_linear(
            args,
            pt,
            c.events@[0].reads@[0].bounds@[0].den(),
        ) matches Some(top) && lo <= 4 * pt[0] && 4 * pt[0] + 4 <= lo
            + c.events@[0].reads@[0].cells@[0].width as int * top,
{
    reveal(place_within);
    let p = Place {
        buf: pr.x,
        l: word_d0_den(pr.x).index,
        bs: seq![const_linear(pr.n)],
        k: 4,
        w: 4,
    };
    assert(eval_linear(args, pt, seq![const_linear(pr.n)][0]) == Some(pr.n));
    assert(at_box(args, pt, p.bs));
    lemma_d0_value(args, pt, pr.x);
}

/// **Where a pair's words lie at one point**: the first word lies inside the block (`place_within`)
/// at byte `i` of it; the two words are the source's and the slot's word there, one each.
proof fn lemma_pair_offset(
    c: ContractData,
    f: FrameData,
    mv: CopyMove,
    args: Args,
    fr: FillRun,
    pr: PairAt,
    pt: Point,
) -> (i: int)
    requires
        block_at(c, mv, args, fr.s, fr.d, fr.n),
        eval_linear(args, Seq::empty(), mv.shift) == Some(0int),
        mv.source == BufferId(c.events@[0].reads@[0].cells@[0].buffer.0 as nat),
        c.events@[0].writes@[0].cells@.len() >= 1,
        mv.destination == BufferId(c.events@[0].writes@[0].cells@[0].buffer.0 as nat),
        ends_of(c, pr.x, pr.y),
        place_within(
            f.params@,
            block_first(c.events@[0].reads@[0]),
            c.events@[0].reads@[0].bounds@[0].den(),
            c.events@[0].reads@[0].cells@[0].width as int,
            Place {
                buf: pr.x,
                l: word_d0_den(pr.x).index,
                bs: seq![const_linear(pr.n)],
                k: 4,
                w: 4,
            },
        ),
        params_in(args, f.params@),
        in_box(args, pt, 1, seq![const_linear(pr.n)]),
    ensures
        0 <= i && i + 4 <= fr.n,
        (word_addr(args, pt, word_d0_den(pr.x)) == Some(addr_plus(fr.s, i)) && word_addr(
            args,
            pt,
            word_d0_den(pr.y),
        ) == Some(addr_plus(fr.d, i))) || (word_addr(args, pt, word_d0_den(pr.x)) == Some(
            addr_plus(fr.d, i),
        ) && word_addr(args, pt, word_d0_den(pr.y)) == Some(addr_plus(fr.s, i))),
{
    let i = lemma_pair_index(c, f, mv, args, fr, pr, pt);
    lemma_pair_addrs(c, mv, args, fr, pr, pt, i);
    i
}

/// A pair's first word at one point is at byte `i` of the block: the source's first byte and the
/// slot's are the two buffers' bases plus `4 * pt[0] - i`.
proof fn lemma_pair_index(
    c: ContractData,
    f: FrameData,
    mv: CopyMove,
    args: Args,
    fr: FillRun,
    pr: PairAt,
    pt: Point,
) -> (i: int)
    requires
        block_at(c, mv, args, fr.s, fr.d, fr.n),
        eval_linear(args, Seq::empty(), mv.shift) == Some(0int),
        place_within(
            f.params@,
            block_first(c.events@[0].reads@[0]),
            c.events@[0].reads@[0].bounds@[0].den(),
            c.events@[0].reads@[0].cells@[0].width as int,
            Place {
                buf: pr.x,
                l: word_d0_den(pr.x).index,
                bs: seq![const_linear(pr.n)],
                k: 4,
                w: 4,
            },
        ),
        params_in(args, f.params@),
        in_box(args, pt, 1, seq![const_linear(pr.n)]),
    ensures
        0 <= i && i + 4 <= fr.n,
        pt.len() == 1,
        args.base.contains_key(mv.source) && args.base.contains_key(mv.destination),
        fr.s == addr_plus(args.base[mv.source], 4 * pt[0] - i),
        fr.d == addr_plus(args.base[mv.destination], 4 * pt[0] - i),
{
    lemma_word_inside(c, f, args, pr, pt);
    reveal(block_at);
    let r = c.events@[0].reads@[0];
    let lo = eval_linear(args, Seq::empty(), block_first(r))->Some_0;
    assert(eval_linear(args, pt, block_first(r)) == Some(lo));
    assert(eval_linear(args, pt, r.bounds@[0].den()) == eval_linear(
        args,
        Seq::empty(),
        r.bounds@[0].den(),
    ));
    4 * pt[0] - lo
}

/// The pair's two words, at index `pt[0]`, are the source's and the slot's word at byte `i` of the
/// block, one each.
proof fn lemma_pair_addrs(
    c: ContractData,
    mv: CopyMove,
    args: Args,
    fr: FillRun,
    pr: PairAt,
    pt: Point,
    i: int,
)
    requires
        pt.len() == 1,
        args.base.contains_key(mv.source) && args.base.contains_key(mv.destination),
        fr.s == addr_plus(args.base[mv.source], 4 * pt[0] - i),
        fr.d == addr_plus(args.base[mv.destination], 4 * pt[0] - i),
        mv.source == BufferId(c.events@[0].reads@[0].cells@[0].buffer.0 as nat),
        c.events@[0].writes@[0].cells@.len() >= 1,
        mv.destination == BufferId(c.events@[0].writes@[0].cells@[0].buffer.0 as nat),
        ends_of(c, pr.x, pr.y),
    ensures
        (word_addr(args, pt, word_d0_den(pr.x)) == Some(addr_plus(fr.s, i)) && word_addr(
            args,
            pt,
            word_d0_den(pr.y),
        ) == Some(addr_plus(fr.d, i))) || (word_addr(args, pt, word_d0_den(pr.x)) == Some(
            addr_plus(fr.d, i),
        ) && word_addr(args, pt, word_d0_den(pr.y)) == Some(addr_plus(fr.s, i))),
{
    lemma_d0_value(args, pt, pr.x);
    lemma_d0_value(args, pt, pr.y);
}

/// The 4 bytes at byte `i` of the slot are those at byte `i` of the source after the fill, and the
/// source's own.
proof fn lemma_same_4_bytes(fr: FillRun, i: int)
    requires
        copied(fr.m0, fr.m1, fr.s, fr.d, fr.n),
        0 <= i && i + 4 <= fr.n,
    ensures
        same_4_bytes(fr.m1, addr_plus(fr.d, i), addr_plus(fr.s, i)),
        same_4_bytes(fr.m1, addr_plus(fr.s, i), addr_plus(fr.s, i)),
{
    reveal(same_4_bytes);
    lemma_copied_at(fr, i);
    lemma_copied_at(fr, i + 1);
    lemma_copied_at(fr, i + 2);
    lemma_copied_at(fr, i + 3);
    assert(addr_plus(addr_plus(fr.s, i), 0) == addr_plus(fr.s, i) && addr_plus(
        addr_plus(fr.d, i),
        0,
    ) == addr_plus(fr.d, i));
    assert(addr_plus(addr_plus(fr.s, i), 1) == addr_plus(fr.s, i + 1) && addr_plus(
        addr_plus(fr.d, i),
        1,
    ) == addr_plus(fr.d, i + 1));
    assert(addr_plus(addr_plus(fr.s, i), 2) == addr_plus(fr.s, i + 2) && addr_plus(
        addr_plus(fr.d, i),
        2,
    ) == addr_plus(fr.d, i + 2));
    assert(addr_plus(addr_plus(fr.s, i), 3) == addr_plus(fr.s, i + 3) && addr_plus(
        addr_plus(fr.d, i),
        3,
    ) == addr_plus(fr.d, i + 3));
}

/// Byte `j` of the slot after the fill is byte `j` of the source, which is as it was.
proof fn lemma_copied_at(fr: FillRun, j: int)
    requires
        copied(fr.m0, fr.m1, fr.s, fr.d, fr.n),
        0 <= j < fr.n,
    ensures
        fr.m1.bytes.contains_key(addr_plus(fr.s, j)) && fr.m1.bytes.contains_key(
            addr_plus(fr.d, j),
        ),
        fr.m1.bytes[addr_plus(fr.d, j)] == fr.m1.bytes[addr_plus(fr.s, j)],
{
    reveal(copied);
    assert(fr.m0.bytes.contains_key(addr_plus(fr.s, j)));
}

/// The pair's two words, one at byte `i` of the source and one at byte `i` of the slot, have one
/// value after the fill.
proof fn lemma_pair_values(args: Args, fr: FillRun, pr: PairAt, pt: Point, i: int)
    requires
        (word_addr(args, pt, word_d0_den(pr.x)) == Some(addr_plus(fr.s, i)) && word_addr(
            args,
            pt,
            word_d0_den(pr.y),
        ) == Some(addr_plus(fr.d, i))) || (word_addr(args, pt, word_d0_den(pr.x)) == Some(
            addr_plus(fr.d, i),
        ) && word_addr(args, pt, word_d0_den(pr.y)) == Some(addr_plus(fr.s, i))),
        copied(fr.m0, fr.m1, fr.s, fr.d, fr.n),
        0 <= i && i + 4 <= fr.n,
    ensures
        word_value(fr.m1, args, pt, word_d0_den(pr.x)) is Some,
        word_value(fr.m1, args, pt, word_d0_den(pr.x)) == word_value(
            fr.m1,
            args,
            pt,
            word_d0_den(pr.y),
        ),
{
    let (sa, da) = (addr_plus(fr.s, i), addr_plus(fr.d, i));
    lemma_same_4_bytes(fr, i);
    if word_addr(args, pt, word_d0_den(pr.x)) == Some(sa) {
        lemma_word_reads(fr.m1, args, pt, pr.x, sa, sa);
        lemma_word_reads(fr.m1, args, pt, pr.y, da, sa);
    } else {
        lemma_word_reads(fr.m1, args, pt, pr.x, da, sa);
        lemma_word_reads(fr.m1, args, pt, pr.y, sa, sa);
    }
}

/// **At one point, a word pair is 0 after the fill**: both words read the same 4 bytes.
proof fn lemma_pair_point(
    c: ContractData,
    f: FrameData,
    mv: CopyMove,
    args: Args,
    fr: FillRun,
    pr: PairAt,
    pt: Point,
)
    requires
        block_at(c, mv, args, fr.s, fr.d, fr.n),
        eval_linear(args, Seq::empty(), mv.shift) == Some(0int),
        mv.source == BufferId(c.events@[0].reads@[0].cells@[0].buffer.0 as nat),
        c.events@[0].writes@[0].cells@.len() >= 1,
        mv.destination == BufferId(c.events@[0].writes@[0].cells@[0].buffer.0 as nat),
        ends_of(c, pr.x, pr.y),
        place_within(
            f.params@,
            block_first(c.events@[0].reads@[0]),
            c.events@[0].reads@[0].bounds@[0].den(),
            c.events@[0].reads@[0].cells@[0].width as int,
            Place {
                buf: pr.x,
                l: word_d0_den(pr.x).index,
                bs: seq![const_linear(pr.n)],
                k: 4,
                w: 4,
            },
        ),
        params_in(args, f.params@),
        copied(fr.m0, fr.m1, fr.s, fr.d, fr.n),
        in_box(args, pt, 1, seq![const_linear(pr.n)]),
    ensures
        eval_affine(fr.m1, args, pt, pair_den(pr.x, pr.y, 0)->AllHold_conclusion) == Some(0int),
{
    let i = lemma_pair_offset(c, f, mv, args, fr, pr, pt);
    lemma_pair_values(args, fr, pr, pt, i);
    lemma_pair_sum(fr.m1, args, pt, pr.x, pr.y);
}

/// **A word pair holds after the fill**: at every point of its box its conclusion is 0
/// (`lemma_pair_point`).
proof fn lemma_pair_holds(
    c: ContractData,
    f: FrameData,
    mv: CopyMove,
    a: AssertData,
    args: Args,
    fr: FillRun,
)
    requires
        copy_form(c),
        form_names(c, mv),
        pair_ok(f, c, a),
        params_in(args, f.params@),
        received(c.den().events[0].launches[0], args, fr.m0) == copy_words(fr.s, fr.d, fr.n),
        copied(fr.m0, fr.m1, fr.s, fr.d, fr.n),
    ensures
        holds(no_codecs(), fr.m1, args, IMap::empty(), a.den(), IMap::empty()),
{
    let (x, y, nn) = lemma_pair_ok(f, c, a);
    lemma_block_words(c, mv, args, fr.m0, fr.s, fr.d, fr.n);
    lemma_no_shift(c, mv, args);
    let pr = PairAt { x, y, n: nn };
    let conc = pair_den(x, y, nn)->AllHold_conclusion;
    assert(conc == pair_den(x, y, 0)->AllHold_conclusion);
    assert forall|pt: Point| #[trigger]
        in_box(args, pt, 1, seq![const_linear(nn)]) implies guards_defined(
        fr.m1,
        args,
        pt,
        Seq::empty(),
    ) && (guards_hold(fr.m1, args, pt, Seq::empty()) ==> match eval_affine(fr.m1, args, pt, conc) {
        Some(v) => v >= 0,
        None => false,
    }) by {
        lemma_pair_point(c, f, mv, args, fr, pr, pt);
    }
}

/// **The facts after a fill hold**: each is a word pair it makes true, or its count's lower bound,
/// which `binds` checked.
proof fn lemma_post_holds(c: ContractData, f: FrameData, mv: CopyMove, args: Args, fr: FillRun)
    requires
        copy_form(c),
        form_names(c, mv),
        host_facts(f, c),
        params_in(args, f.params@),
        counts_hold(c, args),
        received(c.den().events[0].launches[0], args, fr.m0) == copy_words(fr.s, fr.d, fr.n),
        copied(fr.m0, fr.m1, fr.s, fr.d, fr.n),
    ensures
        ints_hold(c.den().events[0].int_post, fr.m1, args),
{
    let m1 = fr.m1;
    lemma_copy_slots(c);
    let e = c.events@[0];
    lemma_contract_den(c);
    lemma_event_den(e);
    assert(c.den().events[0].int_post == asserts_den(e.int_post@));
    assert forall|i: int| 0 <= i < c.den().events[0].int_post.len() implies !(
    c.den().events[0].int_post[i] is Stores) && holds(
        no_codecs(),
        m1,
        args,
        IMap::empty(),
        #[trigger] c.den().events[0].int_post[i],
        IMap::empty(),
    ) by {
        let a = e.int_post@[i];
        assert(c.den().events[0].int_post[i] == a.den());
        lemma_host_facts(f, c, i);
        if pair_ok(f, c, a) {
            let _ = lemma_pair_ok(f, c, a);
            lemma_pair_holds(c, f, mv, a, args, fr);
        } else {
            lemma_counts_den(a, e.reads@[0]);
            lemma_count_holds(c, args, i, m1);
        }
    }
}

/// **A fill reads its whole source and writes its slot, in one buffer**, at any memory: the
/// launch's three words are the bytes that the views cover.
proof fn lemma_fill_writes(c: ContractData, args: Args, src: DevRange, dst: DevRange, m: Mem)
    requires
        fill_binds(c, args, src, dst),
    ensures
        c.den().events.len() == 1,
        src.addrs().subset_of(views_footprint(m, args, c.den().events[0].reads)),
        dst.addrs() == views_write_bytes(m, args, c.den().events[0].writes),
        forall|b: BufferId, b2: BufferId| #[trigger]
            event_writes_buffer(c.den().events[0], b) && #[trigger] event_writes_buffer(
                c.den().events[0],
                b2,
            ) ==> b == b2,
{
    reveal(fill_binds);
    let mv = lemma_form_move(c);
    let (s, d, n) = (src.addr(), dst.addr(), src.len());
    lemma_fill_received(c, args, src, dst, m);
    assert(fill_words(src, dst) == copy_words(s, d, n));
    lemma_copy_footprint(c, mv, args, m, CopyRun { source: s, destination: d, bytes: n });
    assert(src.addrs() == byte_range(s, n));
    assert(dst.addrs() == byte_range(d, n));
    lemma_copy_touches(c, mv);
}

/// **Where a run of the fill fits** (`HostKernel::lemma_fits`): one event; the source range lies in
/// what the read covers; the slot range is exactly the write bytes; and the facts after it hold at
/// every memory that kept everything outside the slot, holds the run's bytes in the slot and the
/// source's at the source.
proof fn lemma_fill_fits(
    c: ContractData,
    args: Args,
    src: DevRange,
    from: Seq<u8>,
    after: SlotView,
    m0: Mem,
)
    requires
        fill_binds(c, args, src, after.range),
        fill_runs(from, after),
        from.len() == src.len(),
        after.bytes.len() == after.range.len(),
    ensures
        c.den().events.len() == 1,
        src.addrs().subset_of(views_footprint(m0, args, c.den().events[0].reads)),
        after.range.addrs() == views_write_bytes(m0, args, c.den().events[0].writes),
        forall|m1: Mem|
            same_outside(m0, m1, after.range.addrs()) && #[trigger] holds_at(
                m1,
                after.range@,
                after.bytes,
            ) && holds_at(m1, src@, from) ==> ints_hold(c.den().events[0].int_post, m1, args),
{
    reveal(fill_binds);
    let f = choose|f: FrameData| #[trigger]
        ports_inside(f, c) && host_facts(f, c) && params_in(args, f.params@);
    let mv = lemma_form_move(c);
    let dst = after.range;
    lemma_fill_writes(c, args, src, dst, m0);
    assert forall|m1: Mem|
        same_outside(m0, m1, dst.addrs()) && #[trigger] holds_at(m1, dst@, after.bytes) && holds_at(
            m1,
            src@,
            from,
        ) implies ints_hold(c.den().events[0].int_post, m1, args) by {
        lemma_fits_post(c, f, mv, args, src, after, m1);
    }
}

/// The facts after the fill hold at a memory with the run's bytes in the slot and the source's at
/// the source.
proof fn lemma_fits_post(
    c: ContractData,
    f: FrameData,
    mv: CopyMove,
    args: Args,
    src: DevRange,
    after: SlotView,
    m1: Mem,
)
    requires
        fill_form(c),
        form_names(c, mv),
        host_facts(f, c),
        params_in(args, f.params@),
        counts_hold(c, args),
        received(c.den().events[0].launches[0], args, no_mem()) == fill_words(src, after.range),
        after.bytes.len() == src.len(),
        src.len() == after.range.len(),
        holds_at(m1, after.range@, after.bytes),
        holds_at(m1, src@, after.bytes),
    ensures
        ints_hold(c.den().events[0].int_post, m1, args),
{
    let dst = after.range;
    let s = src.addr();
    let d = dst.addr();
    let n = src.len();
    lemma_fill_received(c, args, src, dst, m1);
    assert(fill_words(src, dst) == copy_words(s, d, n));
    reveal(holds_at);
    assert(src.device() == src@.device() && src.base() == src@.base());
    assert(dst.device() == dst@.device() && dst.base() == dst@.base());
    assert(copied(m1, m1, s, d, n)) by {
        reveal(copied);
        assert forall|i: int| 0 <= i < n implies m1.bytes.contains_key(#[trigger] addr_plus(s, i))
            && m1.bytes.contains_key(addr_plus(d, i)) && m1.bytes[addr_plus(d, i)]
            == m1.bytes[addr_plus(s, i)] && m1.bytes.contains_key(addr_plus(s, i))
            && m1.bytes[addr_plus(s, i)] == m1.bytes[addr_plus(s, i)] by {
            let xs = Addr { device: src.device(), offset: src.base() + i };
            let xd = Addr { device: dst.device(), offset: dst.base() + i };
            assert(addr_plus(s, i) == xs && addr_plus(d, i) == xd);
            assert(m1.bytes[xs] == after.bytes[i]);
            assert(m1.bytes.contains_key(xs));
            assert(m1.bytes[xd] == after.bytes[i]);
            assert(m1.bytes.contains_key(xd));
        }
    }
    lemma_post_holds(c, f, mv, args, FillRun { m0: m1, m1, s, d, n });
}

/// **A run of the fill meets its contract**: the event's bytes are a byte copy of the source into
/// the slot, the facts after it hold (`lemma_post_holds`), and the plan verifier gives the rest
/// (`lemma_plan_copy_meets`).
proof fn lemma_fill_meets(
    c: ContractData,
    from: Seq<u8>,
    src: DevRange,
    after: SlotView,
    sem: Sem,
    ev: UnitEvent,
)
    requires
        fill_runs(from, after),
        fill_binds(c, ev.args, src, after.range),
        ev.events.len() == 1,
        holds_at(ev.events[0].m0, src@, from),
        holds_at(ev.events[0].m1, after.range@, after.bytes),
        ev.events[0].loads.subset_of(src.addrs()),
        ev.events[0].stores.subset_of(after.range.addrs()),
        same_outside(ev.events[0].m0, ev.events[0].m1, ev.events[0].stores),
    ensures
        meets(c.den(), sem, ev),
{
    reveal(fill_binds);
    let args = ev.args;
    let m0 = ev.events[0].m0;
    let m1 = ev.events[0].m1;
    let f = choose|f: FrameData| #[trigger]
        ports_inside(f, c) && host_facts(f, c) && params_in(args, f.params@);
    let mv = lemma_form_move(c);
    let dst = after.range;
    let s = src.addr();
    let d = dst.addr();
    let n = src.len();
    lemma_fill_received(c, args, src, dst, m0);
    assert(fill_words(src, dst) == copy_words(s, d, n));
    reveal(holds_at);
    assert(src.device() == src@.device() && src.base() == src@.base());
    assert(dst.device() == dst@.device() && dst.base() == dst@.base());
    assert(from.len() == src.len() && after.bytes.len() == dst.len() && src.len() == dst.len());
    assert forall|i: int| 0 <= i < n implies m0.bytes.contains_key(#[trigger] addr_plus(s, i))
        && m1.bytes.contains_key(addr_plus(d, i)) && m1.bytes[addr_plus(d, i)]
        == m0.bytes[addr_plus(s, i)] && m1.bytes.contains_key(addr_plus(s, i))
        && m1.bytes[addr_plus(s, i)] == m0.bytes[addr_plus(s, i)] by {
        assert(addr_plus(s, i) == Addr { device: src.device(), offset: src.base() + i });
        assert(addr_plus(d, i) == Addr { device: dst.device(), offset: dst.base() + i });
        assert(0 <= i < from.len());
        let xs = Addr { device: src.device(), offset: src.base() + i };
        let xd = Addr { device: dst.device(), offset: dst.base() + i };
        assert(m0.bytes[xs] == from[i]);
        assert(m0.bytes.contains_key(xs));
        assert(after.bytes == from);
        assert(m1.bytes[xd] == after.bytes[i]);
        assert(m1.bytes.contains_key(xd));
        assert(src.addrs().contains(addr_plus(s, i)));
        assert(!(src.addrs().contains(addr_plus(s, i)) && dst.addrs().contains(addr_plus(s, i))));
        assert(!dst.addrs().contains(addr_plus(s, i)));
        assert(!ev.events[0].stores.contains(addr_plus(s, i)));
        assert(ev.events[0].stores.complement().contains(addr_plus(s, i)));
    }
    let fr = FillRun { m0, m1, s, d, n };
    assert(copied(m0, m1, s, d, n)) by {
        reveal(copied);
    }
    lemma_post_holds(c, f, mv, args, fr);
    assert forall|i: int| 0 <= i < n implies #[trigger] same_byte(
        m1,
        addr_plus(d, i),
        m0,
        addr_plus(s, i),
    ) by {
        assert(m0.bytes.contains_key(addr_plus(s, i)));
    }
    assert(src.addrs() == byte_range(s, n));
    assert(dst.addrs() == byte_range(d, n));
    lemma_byte_copy_run(c, mv, ev, s, d, n);
    lemma_plan_copy_meets(sem, c, f, mv, ev);
}

// ---------------------------------------------------------------- Where a run fits, at a record
/// The three slots the unit's forms name, in the core's terms: the two pointers and the length.
#[verifier::opaque]
closed spec fn fill_slots(u: FillUnit) -> Seq<ArgSlot> {
    seq![
        ArgSlot::Ptr {
            buffer: BufferId(u.src as nat),
            offset: Affine { linear: u.first.den(), words: Seq::empty() },
        },
        ArgSlot::Ptr {
            buffer: BufferId(u.dst as nat),
            offset: Affine { linear: u.moved.den(), words: Seq::empty() },
        },
        ArgSlot::Scalar { value: Affine { linear: u.len.den(), words: Seq::empty() }, width: 8 },
    ]
}

/// The fill's launch's three slots are those its forms name.
proof fn lemma_fill_slots(u: FillUnit)
    requires
        u.unit_ok(),
    ensures
        u.contract().den().events[0].launches[0].slots == fill_slots(u),
{
    reveal(fill_slots);
    let c = u.contract();
    let e = c.events@[0];
    let l = e.launches@[0];
    lemma_contract_den(c);
    lemma_event_den(e);
    reveal(LaunchData::den);
    assert(l.den().slots == l.args@.map_values(|a: ArgData| a.den()));
    assert(l.args@[0]->Ptr_offset.den().words =~= Seq::<(int, Word)>::empty());
    assert(l.args@[1]->Ptr_offset.den().words =~= Seq::<(int, Word)>::empty());
    assert(l.args@[2]->Scalar_value.den().words =~= Seq::<(int, Word)>::empty());
    assert(l.den().slots =~= seq![
        ArgSlot::Ptr {
            buffer: BufferId(u.src as nat),
            offset: Affine { linear: u.first.den(), words: Seq::empty() },
        },
        ArgSlot::Ptr {
            buffer: BufferId(u.dst as nat),
            offset: Affine { linear: u.moved.den(), words: Seq::empty() },
        },
        ArgSlot::Scalar { value: Affine { linear: u.len.den(), words: Seq::empty() }, width: 8 },
    ]);
}

/// Three constant slots receive their values at `args`.
proof fn lemma_three_slots(l: Launch, args: Args, w: Seq<SlotWord>)
    requires
        l.slots.len() == 3 && w.len() == 3,
        slot_word(l.slots[0], args, no_mem()) == w[0],
        slot_word(l.slots[1], args, no_mem()) == w[1],
        slot_word(l.slots[2], args, no_mem()) == w[2],
    ensures
        received(l, args, no_mem()) == w,
{
    reveal(received);
    reveal(slot_word);
    let r = received(l, args, no_mem());
    assert(r.len() == 3);
    assert(r[0] == w[0] && r[1] == w[1] && r[2] == w[2]);
    assert(r =~= w);
}

/// A pointer slot at a word-free offset `o` of buffer `b` receives the base plus `o`'s value.
proof fn lemma_ptr_slot(b: BufferId, o: Linear, args: Args, x: Addr)
    requires
        args.base.contains_key(b),
        eval_linear(args, Seq::empty(), o) matches Some(v) && addr_plus(args.base[b], v) == x,
    ensures
        slot_word(
            ArgSlot::Ptr { buffer: b, offset: Affine { linear: o, words: Seq::empty() } },
            args,
            no_mem(),
        ) == SlotWord::Ptr(Some(x)),
{
    reveal(slot_word);
}

/// A scalar slot of a word-free value `o` receives `o`'s value.
proof fn lemma_scalar_slot(o: Linear, args: Args, n: int)
    requires
        eval_linear(args, Seq::empty(), o) == Some(n),
    ensures
        slot_word(
            ArgSlot::Scalar { value: Affine { linear: o, words: Seq::empty() }, width: 8 },
            args,
            no_mem(),
        ) == SlotWord::Scalar(Some(n), 8),
{
    reveal(slot_word);
}

/// The launch's three words at `args` are `fill_words(src, dst)` when its forms give the two first
/// bytes and the length.
proof fn lemma_bind_words(u: FillUnit, args: Args, src: DevRange, dst: DevRange)
    requires
        u.contract().den().events[0].launches[0].slots == fill_slots(u),
        ranges_at(u, args, src, dst),
    ensures
        received(u.contract().den().events[0].launches[0], args, no_mem()) == fill_words(src, dst),
{
    reveal(fill_slots);
    let l = u.contract().den().events[0].launches[0];
    let w = fill_words(src, dst);
    lemma_ptr_slot(BufferId(u.src as nat), u.first.den(), args, src.addr());
    lemma_ptr_slot(BufferId(u.dst as nat), u.moved.den(), args, dst.addr());
    lemma_scalar_slot(u.len.den(), args, src.len() as int);
    lemma_three_slots(l, args, w);
}

/// The parameters' values in `frame` lie in the ranges `ps` when each named one does.
proof fn lemma_bind_params(frame: InvocationFrame, ps: Seq<(i64, i64)>)
    requires
        forall|q: int|
            0 <= q < ps.len() ==> (#[trigger] param_of(frame.params@, q as nat) matches Some(v)
                && ps[q].0 <= v <= ps[q].1),
    ensures
        params_in(frame_args(frame), ps),
{
    let args = frame_args(frame);
    reveal(params_in);
    assert forall|q: int| 0 <= q < ps.len() implies args.ints.contains_key(ParamId(q as nat))
        && within(args.ints[ParamId(q as nat)], #[trigger] ps[q]) by {
        assert(param_of(frame.params@, q as nat) is Some);
    }
}

/// Every count fact holds at `args` when every stored conclusion evaluates there and is not
/// negative.
proof fn lemma_bind_counts(u: FillUnit, args: Args)
    requires
        u.unit_ok(),
        forall|k: int|
            0 <= k < u.counts@.len() ==> (#[trigger] eval_linear(
                args,
                Seq::empty(),
                u.counts@[k].1.den(),
            ) matches Some(v) && v >= 0),
    ensures
        counts_hold(u.contract(), args),
{
    reveal(counts_hold);
    let c = u.contract();
    let e = c.events@[0];
    assert forall|i: int|
        0 <= i < e.int_post@.len() && counts_fact(
            #[trigger] e.int_post@[i],
            e.reads@[0],
        ) implies holds(
        no_codecs(),
        no_mem(),
        args,
        IMap::empty(),
        e.int_post@[i].den(),
        IMap::empty(),
    ) by {
        let a = e.int_post@[i];
        lemma_counts_den(a, e.reads@[0]);
        assert(param_fact(a));
        let j = choose|j: int|
            0 <= j < u.counts@.len() && u.counts@[j].0 == i && #[trigger] u.counts@[j].1.den()
                == a->AllHold_conclusion.linear.den();
        assert(eval_linear(args, Seq::empty(), u.counts@[j].1.den()) matches Some(v) && v >= 0);
        let d = a.den();
        let (rank, bounds, guards, conclusion) = (
            d->AllHold_rank,
            d->AllHold_bounds,
            d->AllHold_guards,
            d->AllHold_conclusion,
        );
        assert forall|pt: Point| #[trigger] in_box(args, pt, rank, bounds) implies guards_defined(
            no_mem(),
            args,
            pt,
            guards,
        ) && (guards_hold(no_mem(), args, pt, guards) ==> match eval_affine(
            no_mem(),
            args,
            pt,
            conclusion,
        ) {
            Some(v) => v >= 0,
            None => false,
        }) by {
            assert(pt =~= Seq::<int>::empty());
        }
    }
}

/// What `fill_bind` checked gives `fill_binds`.
proof fn lemma_bind_ok(u: FillUnit, frame: InvocationFrame, src: DevRange, dst: DevRange)
    requires
        u.unit_ok(),
        forall|q: int|
            0 <= q < u.params@.len() ==> (#[trigger] param_of(frame.params@, q as nat) matches Some(
                v,
            ) && u.params@[q].0 <= v <= u.params@[q].1),
        received(u.contract().den().events[0].launches[0], frame_args(frame), no_mem())
            == fill_words(src, dst),
        ranges_at(u, frame_args(frame), src, dst),
        forall|x: int|
            0 <= x < u.counts@.len() ==> (#[trigger] eval_linear(
                frame_args(frame),
                Seq::empty(),
                u.counts@[x].1.den(),
            ) matches Some(v) && v >= 0),
    ensures
        fill_binds(u.contract(), frame_args(frame), src, dst),
{
    reveal(fill_binds);
    let args = frame_args(frame);
    lemma_bind_params(frame, u.params@);
    lemma_bind_counts(u, args);
    assert forall|a: Addr| src.addrs().contains(a) implies !dst.addrs().contains(a) by {}
}

/// The record's parameters lie in the plan's ranges.
fn bind_params(u: &FillUnit, frame: &InvocationFrame) -> (r: bool)
    ensures
        r ==> forall|q: int|
            0 <= q < u.params@.len() ==> (#[trigger] param_of(frame.params@, q as nat) matches Some(
                v,
            ) && u.params@[q].0 <= v <= u.params@[q].1),
{
    let mut p: usize = 0;
    while p < u.params.len()
        invariant
            p <= u.params@.len(),
            forall|q: int|
                0 <= q < p ==> (#[trigger] param_of(frame.params@, q as nat) matches Some(v)
                    && u.params@[q].0 <= v <= u.params@[q].1),
        decreases u.params@.len() - p,
    {
        let v = match param_value(&frame.params, p as u64) {
            Some(v) => v,
            None => return false,
        };
        if v < u.params[p].0 || v > u.params[p].1 {
            return false;
        }
        p += 1;
    }
    true
}

/// Every stored count conclusion is not negative at the record.
fn bind_counts(u: &FillUnit, frame: &InvocationFrame) -> (r: bool)
    ensures
        r ==> forall|x: int|
            0 <= x < u.counts@.len() ==> (#[trigger] eval_linear(
                frame_args(*frame),
                Seq::empty(),
                u.counts@[x].1.den(),
            ) matches Some(v) && v >= 0),
{
    let mut k: usize = 0;
    while k < u.counts.len()
        invariant
            k <= u.counts@.len(),
            forall|x: int|
                0 <= x < k ==> (#[trigger] eval_linear(
                    frame_args(*frame),
                    Seq::empty(),
                    u.counts@[x].1.den(),
                ) matches Some(v) && v >= 0),
        decreases u.counts@.len() - k,
    {
        match eval_flat(&u.counts[k].1, frame) {
            Ok(v) => {
                if v < 0 {
                    return false;
                }
            },
            Err(_) => return false,
        }
        k += 1;
    }
    true
}

/// Where the block lies at the record (`fill_bind`'s ranges): the two buffers' bases plus the
/// forms' values, one length in `[1, 2^63)`, the first bytes in 64 bits, the two ranges apart.
pub closed spec fn ranges_at(u: FillUnit, args: Args, src: DevRange, dst: DevRange) -> bool {
    &&& args.base.contains_key(BufferId(u.src as nat)) && args.base.contains_key(
        BufferId(u.dst as nat),
    )
    &&& eval_linear(args, Seq::empty(), u.first.den()) matches Some(v) && addr_plus(
        args.base[BufferId(u.src as nat)],
        v,
    ) == src.addr()
    &&& eval_linear(args, Seq::empty(), u.moved.den()) matches Some(v) && addr_plus(
        args.base[BufferId(u.dst as nat)],
        v,
    ) == dst.addr()
    &&& eval_linear(args, Seq::empty(), u.len.den()) == Some(src.len() as int)
    &&& src.len() == dst.len() && 1 <= src.len() < 0x8000_0000_0000_0000
    &&& 0 <= src.addr().offset < 0x1_0000_0000_0000_0000 && 0 <= dst.addr().offset
        < 0x1_0000_0000_0000_0000
    &&& src.device() != dst.device() || src.addr().offset + src.len() <= dst.addr().offset
        || dst.addr().offset + dst.len() <= src.addr().offset
}

/// The block's two ranges at the record, when they fit.
#[allow(clippy::manual_range_contains, reason = "Verus has no specification for Range::contains")]
fn bind_ranges(u: &FillUnit, frame: &InvocationFrame) -> (r: Option<(DevRange, DevRange)>)
    ensures
        r matches Some((s, d)) ==> ranges_at(*u, frame_args(*frame), s, d),
{
    let ghost args = frame_args(*frame);
    let lo = match eval_flat(&u.first, frame) {
        Ok(v) => v,
        Err(_) => return None,
    };
    let g = match eval_flat(&u.moved, frame) {
        Ok(v) => v,
        Err(_) => return None,
    };
    let n = match eval_flat(&u.len, frame) {
        Ok(v) => v,
        Err(_) => return None,
    };
    if lo < -0x1_0000_0000_0000_0000 || lo > 0x1_0000_0000_0000_0000 || g < -0x1_0000_0000_0000_0000
        || g > 0x1_0000_0000_0000_0000 {
        return None;
    }
    let (sdev, sbase) = base_value(frame.bases.as_slice(), u.src)?;
    let (ddev, dbase) = base_value(frame.bases.as_slice(), u.dst)?;
    let s = sbase as i128 + lo;
    let d = dbase as i128 + g;
    if n < 1 || n >= 0x8000_0000_0000_0000 || s < 0 || s >= 0x1_0000_0000_0000_0000 || d < 0 || d
        >= 0x1_0000_0000_0000_0000 {
        return None;
    }
    if sdev == ddev && s < d + n && d < s + n {
        return None;
    }
    let src = DevRange::new(sdev, s as u64, n as u64);
    let dst = DevRange::new(ddev, d as u64, n as u64);
    proof {
        assert(args.base[BufferId(u.src as nat)] == Addr {
            device: DeviceId(sdev as nat),
            offset: sbase as int,
        });
        assert(args.base[BufferId(u.dst as nat)] == Addr {
            device: DeviceId(ddev as nat),
            offset: dbase as int,
        });
    }
    Some((src, dst))
}

/// **Where a fill runs at a record** (`HostKernel::bind`): its parameters inside the plan's ranges,
/// the source's and the slot's first bytes (the buffers' bases plus the launch's forms), one length
/// of at least 1 and below 2^63, the two ranges apart, and every count fact true. `None` otherwise:
/// the record does not run it.
pub fn fill_bind(u: &FillUnit, frame: &InvocationFrame) -> (r: Option<(DevRange, DevRange)>)
    ensures
        r matches Some((s, d)) ==> fill_binds(u.contract(), frame_args(*frame), s, d),
{
    proof {
        use_type_invariant(u);
    }
    if !bind_params(u, frame) || !bind_counts(u, frame) {
        return None;
    }
    let (src, dst) = bind_ranges(u, frame)?;
    proof {
        lemma_fill_slots(*u);
        lemma_bind_words(*u, frame_args(*frame), src, dst);
        lemma_bind_ok(*u, *frame, src, dst);
    }
    Some((src, dst))
}

/// **The host fill kernel** (`HostKernel`): a unit is a fill (`fill_unit_of`); its contract is the
/// plan's; a run is one memory copy of the source into the slot.
pub struct FillKernel;

impl<B: Backend> HostKernel<B> for FillKernel {
    type Unit = FillUnit;

    /// The unit is the plan's own contract.
    open spec fn from(&self, u: FillUnit, k: KernelContract) -> bool {
        u.contract().den() == k
    }

    /// A fill, when `fill_unit_of` accepts the contract; otherwise this kernel does not claim it.
    #[allow(clippy::manual_ok_err, reason = "Verus has no specification for Result::ok")]
    fn unit_of(&self, c: &ContractData, f: &FrameData) -> (r: Option<FillUnit>) {
        match fill_unit_of(c, f) {
            Ok(u) => Some(u),
            Err(_) => None,
        }
    }

    /// The unit is the contract it came from (`from`), so it is that contract's plan data.
    fn is_contract(&self, u: &FillUnit, c: &ContractData) -> (r: bool) {
        true
    }

    open spec fn contract(&self, u: FillUnit) -> KernelContract {
        u.contract().den()
    }

    open spec fn binds(&self, u: FillUnit, args: Args, src: DevRange, dst: DevRange) -> bool {
        fill_binds(u.contract(), args, src, dst)
    }

    fn bind(&self, u: &FillUnit, frame: &InvocationFrame) -> (r: Option<(DevRange, DevRange)>) {
        fill_bind(u, frame)
    }

    /// A copy has no body.
    open spec fn body(&self, u: FillUnit, sem: Sem, m0: Mem, args: Args) -> IMap<
        (int, int),
        Tensor,
    > {
        IMap::empty()
    }

    open spec fn sent(&self, u: FillUnit, src: DevRange, dst: DevRange) -> Seq<Sent> {
        seq![
            Sent {
                code: u.contract().den().events[0].launches[0].digest,
                words: fill_words(src, dst),
                grid: seq![],
                block: seq![],
                comm: None,
            },
        ]
    }

    proof fn lemma_sent(&self, u: FillUnit, args: Args, src: DevRange, dst: DevRange, m: Mem) {
        lemma_fill_writes(u.contract(), args, src, dst, m);
        reveal(fill_binds);
        lemma_fill_received(u.contract(), args, src, dst, m);
        lemma_fill_words_ok(src, dst);
    }

    // verus-lint: allow(bytes): the source is host bytes, as the trait's `runs` takes them
    open spec fn runs(&self, u: FillUnit, from: Seq<u8>, src: DevRange, after: SlotView) -> bool {
        fill_runs(from, after)
    }

    /// A copy names no op.
    open spec fn means(&self, u: FillUnit, sem: Sem) -> bool {
        true
    }

    proof fn lemma_fits(
        &self,
        u: FillUnit,
        args: Args,
        src: DevRange,
        from: Seq<u8>,
        after: SlotView,
        m0: Mem,
    ) {
        lemma_fill_fits(u.contract(), args, src, from, after, m0);
    }

    proof fn lemma_meets(
        &self,
        u: FillUnit,
        from: Seq<u8>,
        src: DevRange,
        after: SlotView,
        sem: Sem,
        ev: UnitEvent,
    ) {
        lemma_fill_meets(u.contract(), from, src, after, sem, ev);
    }

    /// A copy has no body: there is no such unit.
    // verus-lint: allow(bytes): the source is host bytes, as the trait's `lemma_numbers` takes them
    proof fn lemma_numbers(
        &self,
        u: FillUnit,
        from: Seq<u8>,
        src: DevRange,
        after: SlotView,
        sem: Sem,
        ev: UnitEvent,
        i: int,
    ) {
        reveal(fill_binds);
        lemma_form_no_body(u.contract());
        lemma_contract_den(u.contract());
    }

    /// One memory copy: the unit binds, so the source and the slot have one length.
    fn run(
        &self,
        b: &B,
        u: &FillUnit,
        from: &LiveHostSlice<'_>,
        args: Ghost<Args>,
        dst: FillSlot<'_, B>,
    ) {
        proof {
            reveal(fill_binds);
        }
        fill_from(dst, from);
    }
}

/// **Fills the slot with the bytes of `from`**, all of them: in one memory copy if they lie in one
/// place, and by the backend's threads if they lie in several.
pub(crate) fn fill_from<B: Backend>(dst: FillSlot<'_, B>, from: &LiveHostSlice<'_>)
    requires
        from.range().len() == dst.now().bytes.len(),
    ensures
        from@.len() == from.range().len(),
        dst.end() == (SlotView {
            device: dst.now().device,
            range: dst.now().range,
            bytes: from@,
            holds: None,
            on: dst.now().on,
            one_copy: dst.now().one_copy,
        }),
{
    let bytes = from.bytes();
    match bytes.stretch() {
        Some(b) => dst.fill(b),
        None => dst.fill_by(bytes.len(), &bytes),
    }
}

/// A copy names no op: every op table means it.
impl<B: Backend, O: OpList, C: CodecList, I> HostKernelIn<B, O, C, I> for FillKernel {
    fn means_by(&self, u: &FillUnit, ops: &[RegisteredSpec], codecs: &[RegisteredSpec]) -> (r:
        bool) {
        true
    }
}

} // verus!
#[cfg(test)]
mod tests;
