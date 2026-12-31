//! **What is read when an assertion is read**: the list of its places, and that this list holds
//! every byte of the core's `footprint` (`reads_all`).
//!
//! A place (`ReadPlace`) is an access of the overlap rule (`overlap::Access`) in a named buffer. An
//! assertion reads:
//! - the words of its guards, at every point of its box: a guard is read before it is known to
//!   hold;
//! - at the points where the guards hold, a value's (`Stores`) cells, the words of the cells'
//!   offsets and of the value's name; of an integer fact the words of its conclusion or value, and
//!   of an `Apart` those of both families.
//!
//! Who asks whether a write spares an assertion asks it of each place of the list, and cannot
//! forget the words of a guard.
//!
//! **One memory or two.** Which points count hangs on the guards, so on the memory in which they
//! are read. The list can also be made with the guards left out (`whole`): each place then counts
//! at every point of the box, and where no cell loads a word either, the places hang on no memory
//! at all (`fixed`). A write at one time then spares the assertion at every other time too.
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
use crate::inside::*;
use crate::overlap::*;
#[cfg(verus_keep_ghost)]
use crate::paged::{lemma_paged_cell_in, paged_fits};
#[cfg(verus_keep_ghost)]
use crate::room::at_box;
use crate::shared_answers::SharedAnswers;
#[cfg(verus_keep_ghost)]
use crate::touch::{assert_fits, guards_fit, ready};
use coral_plan_ir::data::*;
use coral_plan_ir::ids::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::*;
use coral_spec::execution::plan_verifier::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- The statement
/// Bytes that are read out of a buffer: `at`, counted from the start of buffer `buf`.
pub ghost struct ReadPlace {
    /// The buffer.
    pub buf: BufferIx,
    /// The bytes.
    pub at: Access,
}

/// Byte `y` is read at point `q` of place `r`.
// verus-lint: allow(no-new-open-spec): the bytes of one access, which every user of the list unfolds
pub open spec fn taken_at(m: Mem, args: Args, r: ReadPlace, q: Point, y: Addr) -> bool {
    let b = BufferId(r.buf.0 as nat);
    counts(m, args, r.at, q) && args.base.contains_key(b) && (first_byte(
        m,
        args,
        r.at,
        q,
    ) matches Some(o) && byte_range(addr_plus(args.base[b], o), r.at.width).contains(y))
}

/// Byte `y` is read at place `r`, and lies in its buffer.
#[verifier::opaque]
pub open spec fn taken(m: Mem, args: Args, f: FrameData, r: ReadPlace, y: Addr) -> bool {
    buffer_bytes(args, f.den(), BufferId(r.buf.0 as nat)).contains(y) && exists|q: Point|
     #[trigger]
        taken_at(m, args, r, q, y)
}

/// **Every byte that assertion `a` reads is read at one of the places `rs`**, in a memory where the
/// facts `fit` hold, which keep it in its buffers.
#[verifier::opaque]
pub open spec fn reads_all(
    f: FrameData,
    rs: Seq<ReadPlace>,
    a: MemAssert,
    fit: Seq<AssertData>,
) -> bool {
    forall|m: Mem, args: Args, y: Addr| #[trigger]
        footprint(m, args, a).contains(y) && ready(args, f) && ints_hold(asserts_den(fit), m, args)
            ==> exists|i: int| 0 <= i < rs.len() && #[trigger] taken(m, args, f, rs[i], y)
}

/// The places hang on no memory: they have no guard, and no offset loads a word.
#[verifier::opaque]
pub open spec fn fixed(rs: Seq<ReadPlace>) -> bool {
    forall|i: int|
        0 <= i < rs.len() ==> (#[trigger] rs[i]).at.guards.len() == 0 && rs[i].at.at.words.len()
            == 0
}

/// Such a place is read in every memory where it is read in one.
pub proof fn lemma_fixed(
    rs: Seq<ReadPlace>,
    i: int,
    ms: (Mem, Mem),
    args: Args,
    f: FrameData,
    y: Addr,
)
    requires
        fixed(rs),
        0 <= i < rs.len(),
        taken(ms.0, args, f, rs[i], y),
    ensures
        taken(ms.1, args, f, rs[i], y),
{
    reveal(fixed);
    reveal(taken);
    let r = rs[i];
    let q = choose|q: Point| #[trigger] taken_at(ms.0, args, r, q, y);
    assert(sum_words(ms.0, args, q, r.at.at.words, 0) == sum_words(
        ms.1,
        args,
        q,
        r.at.at.words,
        0,
    ));
    assert(guards_hold(ms.1, args, q, r.at.guards));
    assert(taken_at(ms.1, args, r, q, y));
}

// ---------------------------------------------------------------- The list, as plan data
/// What is read at a point: a cell, or an index word.
#[derive(Clone, Copy)]
pub enum ReadBytes<'a> {
    /// A cell of a view.
    Cell(&'a CellData),
    /// An index word.
    Word(&'a WordData),
}

/// `ReadPlace`, as plan data.
#[derive(Clone, Copy)]
pub struct ReadRef<'a> {
    /// The box.
    pub bounds: &'a Vec<LinearData>,
    /// The guards; none where the place is read at every point of the box.
    pub guards: Option<&'a Vec<AffineData>>,
    /// The bytes.
    pub bytes: ReadBytes<'a>,
}

/// The guards that a place may have.
// verus-lint: allow(no-new-open-spec): two cases
pub open spec fn guards_of(guards: Option<&Vec<AffineData>>) -> Seq<AffineData> {
    match guards {
        Some(g) => g@,
        None => Seq::empty(),
    }
}

/// Cell `c` at the points of the box `bs` where `gs` hold.
spec fn cell_place(c: CellData, bs: Seq<LinearData>, gs: Seq<AffineData>) -> ReadPlace {
    ReadPlace {
        buf: c.buffer,
        at: Access {
            bounds: linears_den(bs),
            guards: affines_den(gs),
            at: c.offset.den(),
            factor: 1,
            by: 0,
            width: c.width as nat,
        },
    }
}

/// Index word `w` at the points of the box `bs` where `gs` hold.
spec fn word_place(w: WordData, bs: Seq<LinearData>, gs: Seq<AffineData>) -> ReadPlace {
    ReadPlace { buf: w.buffer, at: word_access(linears_den(bs), affines_den(gs), w.den(), 0) }
}

impl ReadRef<'_> {
    /// The place it denotes.
    pub closed spec fn den(self) -> ReadPlace {
        match self.bytes {
            ReadBytes::Cell(c) => cell_place(*c, self.bounds@, guards_of(self.guards)),
            ReadBytes::Word(w) => word_place(*w, self.bounds@, guards_of(self.guards)),
        }
    }

    /// Its buffer.
    pub fn buffer(&self) -> (r: BufferIx)
        ensures
            r == self.den().buf,
    {
        match self.bytes {
            ReadBytes::Cell(c) => c.buffer,
            ReadBytes::Word(w) => w.buffer,
        }
    }

    /// Whether access `a` never meets it, where the facts `pre` hold: the overlap rule's answer.
    pub fn check_never_met(
        &self,
        ps: &Vec<crate::ranges::Ivl>,
        pre: &Vec<&AssertData>,
        a: AccessRef<'_>,
        answers: &SharedAnswers,
        steps: &mut u64,
    ) -> (r: bool)
        ensures
            r ==> meet_only(ps@, listed(pre@), a.den(), self.den().at, Meeting::Never),
    {
        let none: Vec<AffineData> = Vec::new();
        let guards = match self.guards {
            Some(g) => g,
            None => &none,
        };
        assert(guards@ =~= guards_of(self.guards));
        let bounds = self.bounds;
        match self.bytes {
            ReadBytes::Cell(c) => {
                let b = AccessRef {
                    bounds,
                    guards,
                    at: &c.offset,
                    factor: 1,
                    by: 0,
                    width: c.width,
                };
                assert(b.den() == self.den().at);
                answers.meet_only(ps, pre, (a, b), MeetingRef::Never, steps)
            },
            ReadBytes::Word(w) => {
                let width = kind_width(&w.kind);
                let at = AffineData { linear: copy_linear(&w.index), words: Vec::new() };
                let b = AccessRef { bounds, guards, at: &at, factor: width as i64, by: 0, width };
                assert(at.den().words =~= Seq::empty());
                assert(b.den() == self.den().at);
                answers.meet_only(ps, pre, (a, b), MeetingRef::Never, steps)
            },
        }
    }
}

/// The places that a list denotes.
#[verifier::opaque]
pub open spec fn places_den(rs: Seq<ReadRef>) -> Seq<ReadPlace> {
    rs.map_values(|r: ReadRef| r.den())
}

/// Place `i` of a list.
pub proof fn lemma_place_at(rs: Seq<ReadRef>, i: int)
    requires
        0 <= i < rs.len(),
    ensures
        places_den(rs).len() == rs.len() && places_den(rs)[i] == rs[i].den(),
{
    reveal(places_den);
}

fn copy_linear(l: &LinearData) -> (r: LinearData)
    ensures
        r.den() == l.den(),
{
    let mut terms: Vec<(i64, VarData)> = Vec::new();
    let mut i: usize = 0;
    while i < l.terms.len()
        invariant
            i <= l.terms@.len(),
            terms@ =~= l.terms@.subrange(0, i as int),
        decreases l.terms@.len() - i,
    {
        let x = match &l.terms[i].1 {
            VarData::Dim(d) => VarData::Dim(*d),
            VarData::Param(p) => VarData::Param(ParamIx(p.0)),
            VarData::ItemDiv(m) => VarData::ItemDiv(*m),
            VarData::ItemMod(m) => VarData::ItemMod(*m),
        };
        terms.push((l.terms[i].0, x));
        i += 1;
    }
    let mut stride_terms: Vec<(u64, u64)> = Vec::new();
    let mut i: usize = 0;
    while i < l.stride_terms.len()
        invariant
            i <= l.stride_terms@.len(),
            stride_terms@ =~= l.stride_terms@.subrange(0, i as int),
        decreases l.stride_terms@.len() - i,
    {
        stride_terms.push(l.stride_terms[i]);
        i += 1;
    }
    assert(terms@ =~= l.terms@ && stride_terms@ =~= l.stride_terms@);
    LinearData { constant: l.constant, terms, stride_terms }
}

// ---------------------------------------------------------------- What the list has
/// Place `r` is in the list.
spec fn has(rs: Seq<ReadRef>, r: ReadPlace) -> bool {
    exists|i: int| 0 <= i < rs.len() && (#[trigger] rs[i]).den() == r
}

/// `b` has every place of `a`.
spec fn grown(a: Seq<ReadRef>, b: Seq<ReadRef>) -> bool {
    forall|r: ReadPlace| has(a, r) ==> #[trigger] has(b, r)
}

/// No place of the list has a guard, and no cell loads a word.
spec fn plain(rs: Seq<ReadRef>) -> bool {
    forall|i: int|
        0 <= i < rs.len() ==> (#[trigger] rs[i]).guards is None && (
        rs[i].bytes matches ReadBytes::Cell(c) ==> c.offset.words@.len() == 0)
}

/// Each word that `a` loads is in the list, at the points of `bs` where `gs` hold.
#[verifier::opaque]
spec fn has_words(
    rs: Seq<ReadRef>,
    a: AffineData,
    bs: Seq<LinearData>,
    gs: Seq<AffineData>,
) -> bool {
    forall|k: int|
        0 <= k < a.words@.len() ==> has(rs, word_place((#[trigger] a.words@[k]).1, bs, gs))
}

/// Each word of the guards `ks` is in the list, at every point of `bs`.
#[verifier::opaque]
spec fn has_guards(rs: Seq<ReadRef>, ks: Seq<AffineData>, bs: Seq<LinearData>) -> bool {
    forall|g: int| 0 <= g < ks.len() ==> has_words(rs, #[trigger] ks[g], bs, Seq::empty())
}

proof fn lemma_push(rs: Seq<ReadRef>, r: ReadRef)
    ensures
        grown(rs, rs.push(r)),
        has(rs.push(r), r.den()),
{
    let to = rs.push(r);
    assert(to[rs.len() as int] == r);
    assert forall|x: ReadPlace| has(rs, x) implies #[trigger] has(to, x) by {
        let i = choose|i: int| 0 <= i < rs.len() && (#[trigger] rs[i]).den() == x;
        assert(to[i].den() == x);
    }
}

proof fn lemma_grown(
    a: Seq<ReadRef>,
    b: Seq<ReadRef>,
    x: AffineData,
    bs: Seq<LinearData>,
    gs: Seq<AffineData>,
)
    requires
        grown(a, b),
        has_words(a, x, bs, gs),
    ensures
        has_words(b, x, bs, gs),
{
    reveal(has_words);
}

fn list_words<'a>(
    a: &'a AffineData,
    bounds: &'a Vec<LinearData>,
    guards: Option<&'a Vec<AffineData>>,
    rs: &mut Vec<ReadRef<'a>>,
)
    ensures
        grown(old(rs)@, final(rs)@),
        has_words(final(rs)@, *a, bounds@, guards_of(guards)),
        guards is None && plain(old(rs)@) ==> plain(final(rs)@),
{
    let ghost rs0 = rs@;
    let mut k: usize = 0;
    while k < a.words.len()
        invariant
            k <= a.words@.len(),
            grown(rs0, rs@),
            guards is None && plain(rs0) ==> plain(rs@),
            forall|j: int|
                0 <= j < k ==> has(
                    rs@,
                    word_place((#[trigger] a.words@[j]).1, bounds@, guards_of(guards)),
                ),
        decreases a.words@.len() - k,
    {
        let r = ReadRef { bounds, guards, bytes: ReadBytes::Word(&a.words[k].1) };
        proof {
            lemma_push(rs@, r);
        }
        rs.push(r);
        k += 1;
    }
    proof {
        reveal(has_words);
    }
}

fn list_guards<'a>(ks: &'a Vec<AffineData>, bounds: &'a Vec<LinearData>, rs: &mut Vec<ReadRef<'a>>)
    ensures
        grown(old(rs)@, final(rs)@),
        has_guards(final(rs)@, ks@, bounds@),
        plain(old(rs)@) ==> plain(final(rs)@),
{
    let ghost rs0 = rs@;
    let mut g: usize = 0;
    while g < ks.len()
        invariant
            g <= ks@.len(),
            grown(rs0, rs@),
            plain(rs0) ==> plain(rs@),
            forall|j: int| 0 <= j < g ==> has_words(rs@, #[trigger] ks@[j], bounds@, Seq::empty()),
        decreases ks@.len() - g,
    {
        let ghost rs1 = rs@;
        list_words(&ks[g], bounds, None, rs);
        proof {
            assert forall|j: int| 0 <= j < g implies has_words(
                rs@,
                #[trigger] ks@[j],
                bounds@,
                Seq::empty(),
            ) by {
                lemma_grown(rs1, rs@, ks@[j], bounds@, Seq::empty());
            }
        }
        g += 1;
    }
    proof {
        reveal(has_guards);
    }
}

// ---------------------------------------------------------------- That the list has every byte
/// A byte that `a` loads at a point is read at one of the places, where the list has its words.
proof fn lemma_words_taken(
    rs: Seq<ReadRef>,
    a: AffineData,
    bg: (Seq<LinearData>, Seq<AffineData>),
    at: (Mem, Args, FrameData),
    q: Point,
    y: Addr,
)
    requires
        has_words(rs, a, bg.0, bg.1),
        words_fit(at.2, a, linears_den(bg.0)),
        ready(at.1, at.2),
        at_box(at.1, q, linears_den(bg.0)),
        guards_hold(at.0, at.1, q, affines_den(bg.1)),
        affine_reads(at.1, q, a.den()).contains(y),
    ensures
        exists|i: int|
            0 <= i < places_den(rs).len() && #[trigger] taken(
                at.0,
                at.1,
                at.2,
                places_den(rs)[i],
                y,
            ),
{
    let (m, args, f) = at;
    let k = choose|k: int|
        0 <= k < a.den().words.len() && #[trigger] word_bytes(args, q, a.den().words[k].1).contains(
            y,
        );
    let w = a.words@[k].1;
    assert(a.den().words[k].1 == w.den());
    reveal(has_words);
    reveal(words_fit);
    reveal(ready);
    reveal(taken);
    let r = word_place(w, bg.0, bg.1);
    assert(has(rs, r));
    let i = choose|i: int| 0 <= i < rs.len() && (#[trigger] rs[i]).den() == r;
    lemma_place_at(rs, i);
    assert(buf_ready(args, f, w.buffer.0 as int));
    lemma_word_in(args, f, q, w, linears_den(bg.0));
    assert(sum_words(m, args, q, r.at.at.words, 0) == Some(0int));
    assert(taken_at(m, args, r, q, y));
    assert(taken(m, args, f, places_den(rs)[i], y));
}

/// A family of an integer fact: its guards' words, and its value's where they hold.
proof fn lemma_family_taken(
    rs: Seq<ReadRef>,
    fam: (Seq<LinearData>, Seq<AffineData>, AffineData, Seq<AffineData>),
    at: (Mem, Args, FrameData),
    q: Point,
    y: Addr,
)
    requires
        has_guards(rs, fam.1, fam.0) && has_words(rs, fam.2, fam.0, fam.3),
        fam.3 == fam.1 || fam.3.len() == 0,
        guards_fit(at.2, fam.1, linears_den(fam.0)) && words_fit(at.2, fam.2, linears_den(fam.0)),
        ready(at.1, at.2),
        at_box(at.1, q, linears_den(fam.0)),
        guards_reads(at.1, q, affines_den(fam.1)).contains(y) || (guards_hold(
            at.0,
            at.1,
            q,
            affines_den(fam.1),
        ) && affine_reads(at.1, q, fam.2.den()).contains(y)),
    ensures
        exists|i: int|
            0 <= i < places_den(rs).len() && #[trigger] taken(
                at.0,
                at.1,
                at.2,
                places_den(rs)[i],
                y,
            ),
{
    let (bs, gs, value, held) = fam;
    let gd = affines_den(gs);
    if guards_reads(at.1, q, gd).contains(y) {
        let g = choose|g: int|
            0 <= g < gd.len() && #[trigger] affine_reads(at.1, q, gd[g]).contains(y);
        assert(gd[g] == gs[g].den());
        reveal(has_guards);
        reveal(guards_fit);
        lemma_words_taken(rs, gs[g], (bs, Seq::empty()), at, q, y);
    } else {
        lemma_words_taken(rs, value, (bs, held), at, q, y);
    }
}

fn list_family<'a>(
    bounds: &'a Vec<LinearData>,
    guards: &'a Vec<AffineData>,
    value: &'a AffineData,
    whole: bool,
    rs: &mut Vec<ReadRef<'a>>,
) -> (held: Ghost<Seq<AffineData>>)
    ensures
        grown(old(rs)@, final(rs)@),
        has_guards(final(rs)@, guards@, bounds@) && has_words(final(rs)@, *value, bounds@, held@),
        held@ == guards@ || held@.len() == 0,
        whole && plain(old(rs)@) ==> plain(final(rs)@),
{
    let held = if whole {
        None
    } else {
        Some(guards)
    };
    list_words(value, bounds, held, rs);
    let ghost rs1 = rs@;
    list_guards(guards, bounds, rs);
    proof {
        lemma_grown(rs1, rs@, *value, bounds@, guards_of(held));
    }
    Ghost(guards_of(held))
}

/// **The places that integer fact `x` reads.** With `whole` its guards are left out, and the places
/// hang on no memory.
pub fn reads_of_fact<'a>(f: Ghost<FrameData>, x: &'a AssertData, whole: bool) -> (r: Vec<
    ReadRef<'a>,
>)
    requires
        assert_fits(f@, *x),
    ensures
        reads_all(f@, places_den(r@), x.den(), Seq::empty()),
        whole ==> fixed(places_den(r@)),
{
    proof {
        reveal(assert_fits);
    }
    let mut rs: Vec<ReadRef<'a>> = Vec::new();
    let ghost mut fams: Seq<(Seq<LinearData>, Seq<AffineData>, AffineData, Seq<AffineData>)> =
        seq![];
    match x {
        AssertData::Stores { .. } => {},
        AssertData::AllHold { bounds, guards, conclusion, .. } => {
            let h = list_family(bounds, guards, conclusion, whole, &mut rs);
            proof {
                fams = seq![(bounds@, guards@, *conclusion, h@)];
            }
        },
        AssertData::Distinct { bounds, guards, value, .. } => {
            let h = list_family(bounds, guards, value, whole, &mut rs);
            proof {
                fams = seq![(bounds@, guards@, *value, h@)];
            }
        },
        AssertData::Apart { left, right } => {
            let h = list_family(&left.bounds, &left.guards, &left.value, whole, &mut rs);
            let ghost rs1 = rs@;
            let k = list_family(&right.bounds, &right.guards, &right.value, whole, &mut rs);
            proof {
                lemma_grown(rs1, rs@, left.value, left.bounds@, h@);
                lemma_guards_grown(rs1, rs@, left.guards@, left.bounds@);
                fams =
                seq![
                    (left.bounds@, left.guards@, left.value, h@),
                    (right.bounds@, right.guards@, right.value, k@),
                ];
            }
        },
    }
    proof {
        lemma_fact_taken(f@, *x, rs@, fams);
        if whole {
            lemma_plain_fixed(rs@);
        }
    }
    rs
}

proof fn lemma_guards_grown(
    a: Seq<ReadRef>,
    b: Seq<ReadRef>,
    ks: Seq<AffineData>,
    bs: Seq<LinearData>,
)
    requires
        grown(a, b),
        has_guards(a, ks, bs),
    ensures
        has_guards(b, ks, bs),
{
    reveal(has_guards);
    assert forall|g: int| 0 <= g < ks.len() implies has_words(
        b,
        #[trigger] ks[g],
        bs,
        Seq::empty(),
    ) by {
        lemma_grown(a, b, ks[g], bs, Seq::empty());
    }
}

proof fn lemma_plain_fixed(rs: Seq<ReadRef>)
    requires
        plain(rs),
    ensures
        fixed(places_den(rs)),
{
    reveal(fixed);
    let ps = places_den(rs);
    assert forall|i: int| 0 <= i < ps.len() implies (#[trigger] ps[i]).at.guards.len() == 0
        && ps[i].at.at.words.len() == 0 by {
        reveal(places_den);
        assert(ps[i] == rs[i].den() && rs[i].guards is None);
    }
}

/// The families of a fact, and that the list has the words of each.
proof fn lemma_fact_taken(
    f: FrameData,
    x: AssertData,
    rs: Seq<ReadRef>,
    fams: Seq<(Seq<LinearData>, Seq<AffineData>, AffineData, Seq<AffineData>)>,
)
    requires
        assert_fits(f, x),
        match x {
            AssertData::Stores { .. } => true,
            AssertData::AllHold { bounds, guards, conclusion, .. } => fams.len() == 1 && fams[0].0
                == bounds@ && fams[0].1 == guards@ && fams[0].2 == conclusion,
            AssertData::Distinct { bounds, guards, value, .. } => fams.len() == 1 && fams[0].0
                == bounds@ && fams[0].1 == guards@ && fams[0].2 == value,
            AssertData::Apart { left, right } => fams.len() == 2 && fams[0].0 == left.bounds@
                && fams[0].1 == left.guards@ && fams[0].2 == left.value && fams[1].0
                == right.bounds@ && fams[1].1 == right.guards@ && fams[1].2 == right.value,
        },
        forall|i: int|
            0 <= i < fams.len() ==> has_guards(rs, (#[trigger] fams[i]).1, fams[i].0) && has_words(
                rs,
                fams[i].2,
                fams[i].0,
                fams[i].3,
            ) && (fams[i].3 == fams[i].1 || fams[i].3.len() == 0),
    ensures
        reads_all(f, places_den(rs), x.den(), Seq::empty()),
{
    reveal(assert_fits);
    reveal(reads_all);
    reveal(AssertData::den);
    let ps = places_den(rs);
    assert forall|m: Mem, args: Args, y: Addr| #[trigger]
        footprint(m, args, x.den()).contains(y) && ready(args, f) && ints_hold(
            asserts_den(Seq::empty()),
            m,
            args,
        ) implies exists|i: int| 0 <= i < ps.len() && #[trigger] taken(m, args, f, ps[i], y) by {
        let at = (m, args, f);
        match x.den() {
            MemAssert::Stores { .. } => {},
            MemAssert::AllHold { rank, bounds, guards, conclusion } => {
                let q = choose|q: Point| #[trigger]
                    in_box(args, q, rank, bounds) && (guards_reads(args, q, guards).contains(y) || (
                    guards_hold(m, args, q, guards) && affine_reads(args, q, conclusion).contains(
                        y,
                    )));
                lemma_family_taken(rs, fams[0], at, q, y);
            },
            MemAssert::Distinct { rank, bounds, guards, value } => {
                let q = choose|q: Point| #[trigger]
                    in_box(args, q, rank, bounds) && (guards_reads(args, q, guards).contains(y) || (
                    guards_hold(m, args, q, guards) && affine_reads(args, q, value).contains(y)));
                lemma_family_taken(rs, fams[0], at, q, y);
            },
            MemAssert::Apart { left, right } => {
                if exists|q: Point| #[trigger]
                    in_box(args, q, left.rank, left.bounds) && (guards_reads(
                        args,
                        q,
                        left.guards,
                    ).contains(y) || (guards_hold(m, args, q, left.guards) && affine_reads(
                        args,
                        q,
                        left.value,
                    ).contains(y))) {
                    let q = choose|q: Point| #[trigger]
                        in_box(args, q, left.rank, left.bounds) && (guards_reads(
                            args,
                            q,
                            left.guards,
                        ).contains(y) || (guards_hold(m, args, q, left.guards) && affine_reads(
                            args,
                            q,
                            left.value,
                        ).contains(y)));
                    lemma_family_taken(rs, fams[0], at, q, y);
                } else {
                    let q = choose|q: Point| #[trigger]
                        in_box(args, q, right.rank, right.bounds) && (guards_reads(
                            args,
                            q,
                            right.guards,
                        ).contains(y) || (guards_hold(m, args, q, right.guards) && affine_reads(
                            args,
                            q,
                            right.value,
                        ).contains(y)));
                    lemma_family_taken(rs, fams[1], at, q, y);
                }
            },
        }
    }
}

// ---------------------------------------------------------------- A value
/// The words of a value's name stay in their buffers, at every point of view `v`'s box.
#[verifier::opaque]
pub open spec fn name_fits(f: FrameData, v: ViewData, t: TargetData) -> bool {
    let bs = linears_den(v.bounds@);
    words_fit(f, t.group, bs) && words_fit(f, t.index, bs) && words_fit(f, t.element, bs)
}

/// The list has every place that value `(v, t)` is read from; the cells and the words beside them
/// at the points where `held` holds.
#[verifier::opaque]
spec fn has_value(rs: Seq<ReadRef>, v: ViewData, t: TargetData, held: Seq<AffineData>) -> bool {
    let bs = v.bounds@;
    &&& has_guards(rs, v.guards@, bs)
    &&& forall|c: int|
        0 <= c < v.cells@.len() ==> has(rs, cell_place(#[trigger] v.cells@[c], bs, held))
            && has_words(rs, v.cells@[c].offset, bs, held)
    &&& has_words(rs, t.group, bs, held) && has_words(rs, t.index, bs, held) && has_words(
        rs,
        t.element,
        bs,
        held,
    )
}

/// **The places that value `(v, t)` is read from.** With `whole` the guards are left out; where no
/// cell loads a word either, the places then hang on no memory.
pub fn reads_of_value<'a>(
    f: Ghost<FrameData>,
    v: &'a ViewData,
    t: &'a TargetData,
    fit: Ghost<Seq<AssertData>>,
    whole: bool,
) -> (r: Vec<ReadRef<'a>>)
    requires
        view_fits_pre(f@, *v, fit@),
        name_fits(f@, *v, *t),
    ensures
        reads_all(f@, places_den(r@), MemAssert::Stores { view: v.den(), target: t.den() }, fit@),
        whole && view_fits(f@, *v) ==> fixed(places_den(r@)),
{
    let held = if whole {
        None
    } else {
        Some(&v.guards)
    };
    let ghost no_words = forall|c: int|
        0 <= c < v.cells@.len() ==> (#[trigger] v.cells@[c]).offset.words@.len() == 0;
    let bounds = &v.bounds;
    let mut rs: Vec<ReadRef<'a>> = Vec::new();
    let mut c: usize = 0;
    while c < v.cells.len()
        invariant
            c <= v.cells@.len(),
            *bounds == v.bounds,
            whole ==> held is None,
            no_words ==> forall|c: int|
                0 <= c < v.cells@.len() ==> (#[trigger] v.cells@[c]).offset.words@.len() == 0,
            whole && no_words ==> plain(rs@),
            forall|j: int|
                0 <= j < c ==> has(
                    rs@,
                    cell_place(#[trigger] v.cells@[j], bounds@, guards_of(held)),
                ) && has_words(rs@, v.cells@[j].offset, bounds@, guards_of(held)),
        decreases v.cells@.len() - c,
    {
        let ghost rs0 = rs@;
        let r = ReadRef { bounds, guards: held, bytes: ReadBytes::Cell(&v.cells[c]) };
        proof {
            lemma_push(rs@, r);
        }
        rs.push(r);
        list_words(&v.cells[c].offset, bounds, held, &mut rs);
        proof {
            assert forall|j: int| 0 <= j < c implies has(
                rs@,
                cell_place(#[trigger] v.cells@[j], bounds@, guards_of(held)),
            ) && has_words(rs@, v.cells@[j].offset, bounds@, guards_of(held)) by {
                assert(grown(rs0, rs@));
                lemma_grown(rs0, rs@, v.cells@[j].offset, bounds@, guards_of(held));
            }
        }
        c += 1;
    }
    let ghost cells = rs@;
    list_guards(&v.guards, bounds, &mut rs);
    let ghost rs0 = rs@;
    list_words(&t.group, bounds, held, &mut rs);
    let ghost rs1 = rs@;
    list_words(&t.index, bounds, held, &mut rs);
    let ghost rs2 = rs@;
    list_words(&t.element, bounds, held, &mut rs);
    proof {
        let gs = guards_of(held);
        assert(grown(cells, rs@) && grown(rs0, rs@) && grown(rs1, rs@) && grown(rs2, rs@));
        lemma_guards_grown(rs0, rs@, v.guards@, bounds@);
        lemma_grown(rs1, rs@, t.group, bounds@, gs);
        lemma_grown(rs2, rs@, t.index, bounds@, gs);
        assert forall|j: int| 0 <= j < v.cells@.len() implies has(
            rs@,
            cell_place(#[trigger] v.cells@[j], bounds@, gs),
        ) && has_words(rs@, v.cells@[j].offset, bounds@, gs) by {
            lemma_grown(cells, rs@, v.cells@[j].offset, bounds@, gs);
        }
        assert(has_value(rs@, *v, *t, gs)) by {
            reveal(has_value);
        }
        assert(gs == v.guards@ || gs.len() == 0);
        lemma_value_taken(f@, *v, *t, fit@, rs@, gs);
        if whole && view_fits(f@, *v) {
            assert(no_words) by {
                reveal(view_fits);
                reveal(cells_fit);
            }
            lemma_plain_fixed(rs@);
        }
    }
    rs
}

/// A byte of a word that a cell's offset reads at a point is read at one of the places.
proof fn lemma_offset_words_taken(
    rs: Seq<ReadRef>,
    vt: (ViewData, TargetData),
    fit: (Seq<AssertData>, Seq<AffineData>),
    at: (Mem, Args, FrameData),
    q: Point,
    y: Addr,
)
    requires
        has_value(rs, vt.0, vt.1, fit.1),
        fit.1 == vt.0.guards@ || fit.1.len() == 0,
        view_fits_pre(at.2, vt.0, fit.0),
        ready(at.1, at.2) && ints_hold(asserts_den(fit.0), at.0, at.1),
        point_ok(at.0, at.1, vt.0.den(), q),
        cells_reads(at.1, q, vt.0.den().cells).contains(y),
    ensures
        exists|i: int|
            0 <= i < places_den(rs).len() && #[trigger] taken(
                at.0,
                at.1,
                at.2,
                places_den(rs)[i],
                y,
            ),
{
    let (m, args, f) = at;
    let (v, held) = (vt.0, fit.1);
    let bs = linears_den(v.bounds@);
    reveal(has_value);
    reveal(ViewData::den);
    let cs = v.den().cells;
    assert(at_box(args, q, bs));
    let c = choose|c: int|
        0 <= c < cs.len() && #[trigger] affine_reads(args, q, cs[c].offset).contains(y);
    let x = v.cells@[c];
    assert(cs[c].offset == x.offset.den());
    lemma_cell_fits(f, v, fit.0, c);
    assert(words_fit(f, x.offset, bs)) by {
        reveal(paged_fits);
        reveal(words_fit);
    }
    lemma_words_taken(rs, x.offset, (v.bounds@, held), at, q, y);
}

/// A byte that a cell itself has at a point is read at one of the places.
proof fn lemma_cell_bytes_taken(
    rs: Seq<ReadRef>,
    vt: (ViewData, TargetData),
    fit: (Seq<AssertData>, Seq<AffineData>),
    at: (Mem, Args, FrameData),
    q: Point,
    y: Addr,
)
    requires
        has_value(rs, vt.0, vt.1, fit.1),
        fit.1 == vt.0.guards@ || fit.1.len() == 0,
        view_fits_pre(at.2, vt.0, fit.0),
        ready(at.1, at.2) && ints_hold(asserts_den(fit.0), at.0, at.1),
        point_ok(at.0, at.1, vt.0.den(), q),
        cells_bytes(at.0, at.1, q, vt.0.den().cells).contains(y),
    ensures
        exists|i: int|
            0 <= i < places_den(rs).len() && #[trigger] taken(
                at.0,
                at.1,
                at.2,
                places_den(rs)[i],
                y,
            ),
{
    let (m, args, f) = at;
    let (v, held) = (vt.0, fit.1);
    let bs = linears_den(v.bounds@);
    reveal(has_value);
    reveal(ViewData::den);
    let cs = v.den().cells;
    assert(at_box(args, q, bs));
    let c = choose|c: int|
        0 <= c < cs.len() && #[trigger] cell_bytes(m, args, q, cs[c]).contains(y);
    let x = v.cells@[c];
    assert(cs[c] == x.den());
    lemma_cell_fits(f, v, fit.0, c);
    lemma_cell_stays((m, args, f), v, fit.0, x, q);
    let r = cell_place(x, v.bounds@, held);
    assert(has(rs, r));
    let i = choose|i: int| 0 <= i < rs.len() && (#[trigger] rs[i]).den() == r;
    lemma_place_at(rs, i);
    reveal(taken);
    assert(taken_at(m, args, r, q, y));
    assert(taken(m, args, f, places_den(rs)[i], y));
}

/// A byte of a cell at a point is read at one of the places, where the list has the cell and the
/// words of its offset.
proof fn lemma_cells_taken(
    rs: Seq<ReadRef>,
    vt: (ViewData, TargetData),
    fit: (Seq<AssertData>, Seq<AffineData>),
    at: (Mem, Args, FrameData),
    q: Point,
    y: Addr,
)
    requires
        has_value(rs, vt.0, vt.1, fit.1),
        fit.1 == vt.0.guards@ || fit.1.len() == 0,
        view_fits_pre(at.2, vt.0, fit.0),
        ready(at.1, at.2) && ints_hold(asserts_den(fit.0), at.0, at.1),
        point_ok(at.0, at.1, vt.0.den(), q),
        cells_reads(at.1, q, vt.0.den().cells).contains(y) || cells_bytes(
            at.0,
            at.1,
            q,
            vt.0.den().cells,
        ).contains(y),
    ensures
        exists|i: int|
            0 <= i < places_den(rs).len() && #[trigger] taken(
                at.0,
                at.1,
                at.2,
                places_den(rs)[i],
                y,
            ),
{
    if cells_reads(at.1, q, vt.0.den().cells).contains(y) {
        lemma_offset_words_taken(rs, vt, fit, at, q, y);
    } else {
        lemma_cell_bytes_taken(rs, vt, fit, at, q, y);
    }
}

proof fn lemma_cell_fits(f: FrameData, v: ViewData, fit: Seq<AssertData>, c: int)
    requires
        view_fits_pre(f, v, fit),
        0 <= c < v.cells@.len(),
    ensures
        cell_fits(f, v.cells@[c], linears_den(v.bounds@), v, fit),
{
    reveal(view_fits_pre);
    reveal(cells_fit_pre);
}

/// A cell or write unit of view `v` that the facts `fit` keep in its buffer lies there at each
/// point of the view.
pub proof fn lemma_cell_stays(
    at: (Mem, Args, FrameData),
    v: ViewData,
    fit: Seq<AssertData>,
    c: CellData,
    q: Point,
)
    requires
        ready(at.1, at.2),
        cell_fits(at.2, c, linears_den(v.bounds@), v, fit),
        ints_hold(asserts_den(fit), at.0, at.1),
        point_ok(at.0, at.1, v.den(), q),
    ensures
        cell_in(at.0, at.1, at.2.den(), q, c.den()),
{
    let (m, args, f) = at;
    reveal(ViewData::den);
    reveal(ready);
    let bs = linears_den(v.bounds@);
    assert(at_box(args, q, bs));
    assert(buf_ready(args, f, c.buffer.0 as int));
    if c.offset.words@.len() == 0 {
        reveal(paged_fits);
        lemma_cell_in(m, args, f, q, c, bs);
    } else {
        lemma_paged_cell_in(m, args, f, q, c, v, fit);
    }
}

/// A list that has a value's places has every byte of its footprint.
proof fn lemma_value_taken(
    f: FrameData,
    v: ViewData,
    t: TargetData,
    fit: Seq<AssertData>,
    rs: Seq<ReadRef>,
    held: Seq<AffineData>,
)
    requires
        has_value(rs, v, t, held),
        held == v.guards@ || held.len() == 0,
        view_fits_pre(f, v, fit),
        name_fits(f, v, t),
    ensures
        reads_all(f, places_den(rs), MemAssert::Stores { view: v.den(), target: t.den() }, fit),
{
    reveal(reads_all);
    let (vd, td, ps) = (v.den(), t.den(), places_den(rs));
    let a = MemAssert::Stores { view: vd, target: td };
    let bs = v.bounds@;
    assert forall|m: Mem, args: Args, y: Addr| #[trigger]
        footprint(m, args, a).contains(y) && ready(args, f) && ints_hold(
            asserts_den(fit),
            m,
            args,
        ) implies exists|i: int| 0 <= i < ps.len() && #[trigger] taken(m, args, f, ps[i], y) by {
        let at = (m, args, f);
        let q = choose|q: Point| #[trigger]
            in_box(args, q, vd.rank, vd.bounds) && (guards_reads(args, q, vd.guards).contains(y)
                || (guards_hold(m, args, q, vd.guards) && (cells_reads(args, q, vd.cells).contains(
                y,
            ) || target_reads(args, q, td).contains(y) || cells_bytes(
                m,
                args,
                q,
                vd.cells,
            ).contains(y))));
        assert(at_box(args, q, linears_den(bs)) && vd.guards == affines_den(v.guards@)) by {
            reveal(ViewData::den);
        }
        if guards_reads(args, q, vd.guards).contains(y) {
            let g = choose|g: int|
                0 <= g < vd.guards.len() && #[trigger] affine_reads(args, q, vd.guards[g]).contains(
                    y,
                );
            assert(vd.guards[g] == v.guards@[g].den());
            assert(words_fit(f, v.guards@[g], linears_den(bs))) by {
                reveal(view_fits_pre);
            }
            assert(has_words(rs, v.guards@[g], bs, Seq::empty())) by {
                reveal(has_value);
                reveal(has_guards);
            }
            lemma_words_taken(rs, v.guards@[g], (bs, Seq::empty()), at, q, y);
        } else if target_reads(args, q, td).contains(y) {
            reveal(has_value);
            reveal(name_fits);
            if affine_reads(args, q, t.group.den()).contains(y) {
                lemma_words_taken(rs, t.group, (bs, held), at, q, y);
            } else if affine_reads(args, q, t.index.den()).contains(y) {
                lemma_words_taken(rs, t.index, (bs, held), at, q, y);
            } else {
                lemma_words_taken(rs, t.element, (bs, held), at, q, y);
            }
        } else {
            lemma_cells_taken(rs, (v, t), (fit, held), at, q, y);
        }
    }
}

} // verus!
