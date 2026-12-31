//! **What the run keeps of a live step, in one line of memory** ([`Line`], 64 bytes), and the table
//! of them ([`Lines`]).
//!
//! The view of the table is the list of [`Slot`]s, a value of the proof: what each line says of its
//! step ([`says`]). Every proof of the run speaks of that list, and only this file knows how a line
//! holds it. What does not fit into a line lies beside it ([`Beside`]): a root's input, and the
//! parents and the fed token of a graph with more than two parent edges or with input tokens of
//! more than eight bytes. On a graph within these limits a step of one token reads and writes its
//! line alone.
#[cfg(verus_keep_ghost)]
use super::LiveStepCounts;
use super::{History, Slot, StepSchema, LiveStep};
use coral_collections::few::Few;
use coral_spec::model::graph::StepId;
use coral_spec::serving::request::ReqId;
use std::sync::Arc;
use vstd::array::array_as_slice;
use vstd::prelude::*;
use vstd::slice::{slice_subrange, slice_to_vec};

verus! {

/// How many parent edges a line has room for.
pub(super) const INLINE_EDGES: usize = 2;

/// How many bytes of a fed token a line has room for.
pub(super) const HERE: usize = 8;

/// A count that says nothing.
pub(super) const NO_COUNT: u32 = u32::MAX;

/// What is in a slot. For a step it is its stage: a rule has three.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub(super) enum InSlot {
    /// Nothing.
    Free,
    /// A request's root.
    Root,
    /// A step at the input stage.
    Input,
    /// A step at the stage of the first output.
    First,
    /// A step at the stage of the steps after it.
    Later,
}

/// What the lines are read with. The graph fixes it at verified startup.
#[derive(Clone, Copy)]
pub(super) struct Form {
    /// The three stages of the graph's rule.
    pub(super) input_stage: u64,
    pub(super) first_stage: u64,
    pub(super) stage: u64,
    /// How many parent edges the graph has.
    pub(super) edges: usize,
    /// The edge that a step of tokens goes on over.
    pub(super) input: usize,
    /// The bytes of an input token.
    pub(super) width: usize,
    /// A line has no room for the parents or for the fed token.
    pub(super) wide: bool,
}

/// The form of the lines of a run on the schema `g`.
pub(super) open spec fn form_of(g: StepSchema) -> Form {
    Form {
        input_stage: g.rule.input_stage,
        first_stage: g.rule.first_stage,
        stage: g.rule.stage,
        edges: g.edges@.len() as usize,
        input: g.input,
        width: g.input_form.width,
        wide: g.edges@.len() > INLINE_EDGES || g.input_form.width > HERE,
    }
}

impl Form {
    /// [`form_of`], executable.
    pub(super) fn of(g: &StepSchema) -> (f: Form)
        ensures
            f == form_of(*g),
            f.wide == (f.edges > INLINE_EDGES || f.width > HERE),
    {
        let edges = g.edges.len();
        let width = g.input_form.width;
        Form {
            input_stage: g.rule.input_stage,
            first_stage: g.rule.first_stage,
            stage: g.rule.stage,
            edges,
            input: g.input,
            width,
            wide: edges > INLINE_EDGES || width > HERE,
        }
    }

    /// The stage that a kind names.
    pub(super) open spec fn stage_of(self, k: InSlot) -> Option<u64> {
        match k {
            InSlot::Free | InSlot::Root => None,
            InSlot::Input => Some(self.input_stage),
            InSlot::First => Some(self.first_stage),
            InSlot::Later => Some(self.stage),
        }
    }

    /// [`Form::stage_of`], executable.
    pub(super) fn read_stage_of_kind(&self, k: InSlot) -> (s: Option<u64>)
        ensures
            s == self.stage_of(k),
    {
        match k {
            InSlot::Free | InSlot::Root => None,
            InSlot::Input => Some(self.input_stage),
            InSlot::First => Some(self.first_stage),
            InSlot::Later => Some(self.stage),
        }
    }
}

/// What the host reads of a live step.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
pub(super) struct Line {
    pub(super) generation: u64,
    pub(super) req: u64,
    /// The step's number.
    pub(super) number: usize,
    /// Its parent's number on each edge; its own number where it has none there.
    pub(super) parents: [usize; INLINE_EDGES],
    /// The token that it was fed.
    pub(super) fed: [u8; HERE],
    /// The length of its chain.
    pub(super) len: u32,
    /// How many tokens of the request's input its chain took in, when its tokens are exactly those.
    pub(super) input_rows: u32,
    pub(super) kind: InSlot,
    /// Its chain took in all of the request's input.
    pub(super) done: bool,
    /// The host knows the tokens of its chain.
    pub(super) known: bool,
    pub(super) was_fed: bool,
    /// Its number and its parents' are known.
    pub(super) numbered: bool,
    /// Something of it lies beside the line.
    pub(super) beside: bool,
    /// Its run has still to take in tokens delivered to its client.
    pub(super) owes: bool,
}

/// What a count of a line says.
pub(super) open spec fn decoded_count(n: u32) -> Option<usize> {
    if n == NO_COUNT {
        None
    } else {
        Some(n as usize)
    }
}

/// [`decoded_count`], executable.
pub(super) fn count_of(n: u32) -> (r: Option<usize>)
    ensures
        r == decoded_count(n),
{
    if n == NO_COUNT {
        None
    } else {
        Some(n as usize)
    }
}

/// The count that says `n`, or nothing where `n` is too large for a line.
fn count(n: Option<usize>) -> (r: u32)
    ensures
        decoded_count(r) == (match n {
            Some(x) if x < NO_COUNT => Some(x),
            _ => None,
        }),
{
    match n {
        Some(x) => if x < NO_COUNT as usize {
            x as u32
        } else {
            NO_COUNT
        },
        None => NO_COUNT,
    }
}

impl Line {
    /// The line of an empty slot.
    pub(super) fn free(generation: u64) -> (x: Line)
        ensures
            x.kind is Free && x.generation == generation && !x.beside && !x.numbered && !x.done
                && !x.was_fed,
    {
        Line {
            generation,
            req: 0,
            number: 0,
            parents: [0;INLINE_EDGES],
            fed: [0;HERE],
            len: NO_COUNT,
            input_rows: NO_COUNT,
            kind: InSlot::Free,
            done: false,
            known: false,
            was_fed: false,
            numbered: false,
            beside: false,
            owes: false,
        }
    }

    /// The step's number, when it is known.
    pub(super) open spec fn number_of(self) -> Option<usize> {
        if self.numbered {
            Some(self.number)
        } else {
            None
        }
    }

    /// It is of a request's root.
    pub(super) fn is_root(&self) -> (b: bool)
        ensures
            b == (self.kind is Root),
    {
        matches!(self.kind, InSlot::Root)
    }

    /// [`Line::number_of`], executable.
    pub(super) fn step(&self) -> (n: Option<usize>)
        ensures
            n == self.number_of(),
    {
        if self.numbered {
            Some(self.number)
        } else {
            None
        }
    }

    /// The step's parent on edge `e`, where the line has it.
    pub(super) open spec fn parent_of(self, e: int) -> Option<usize> {
        if self.parents@[e] < self.number {
            Some(self.parents@[e])
        } else {
            None
        }
    }
}

/// What lies beside a line.
pub(super) struct Beside {
    /// The request's input, of its root.
    pub(super) root: Option<Arc<Vec<u8>>>,
    /// The tokens delivered to the client before a later run, of its root.
    pub(super) delivered: Option<Arc<Vec<u8>>>,
    /// The parents and the fed token of a step whose graph needs more room than a line has.
    pub(super) parents: Vec<Option<usize>>,
    pub(super) fed: Vec<u8>,
}

/// **What the line `x`, with `b` beside it and the tokens `w`, says of a step or a root**: all that
/// `r` has, but for the step's name and chain and the request's input, which are values of the
/// proof alone.
pub(super) open spec fn says(
    f: Form,
    x: Line,
    b: Option<Beside>,
    w: Option<History>,
    r: LiveStep,
) -> bool {
    &&& !(x.kind is Free) && (x.kind is Root) == (r.root is Some)
    &&& x.req == r.req.0 && x.done == r.input_done && x.owes == r.owes
    &&& f.stage_of(x.kind) == r.nums.stage
    &&& decoded_count(x.len) == r.nums.len && decoded_count(x.input_rows) == r.nums.input_rows
    &&& x.number_of() == r.nums.number && x.numbered == (r.nums.parents is Some)
    &&& r.nums.parents matches Some(ps) ==> ps.len() == f.edges && (if f.wide {
        b->0.parents@ == ps
    } else {
        forall|e: int| 0 <= e < f.edges ==> #[trigger] ps[e] == x.parent_of(e)
    })
    &&& x.was_fed == (r.fed is Some)
    &&& r.fed matches Some(d) ==> d.len() == f.width && (if f.wide {
        b->0.fed@ == d
    } else {
        x.fed@.subrange(0, f.width as int) == d
    })
    &&& x.beside == (b is Some) && x.beside == (f.wide || r.root is Some)
    &&& b matches Some(b) ==> (match b.root {
        Some(w) => r.root == Some(w@),
        None => r.root is None,
    }) && (match b.delivered {
        Some(w) => r.delivered == w@ && r.root is Some,
        None => r.delivered == Seq::<u8>::empty(),
    })
    &&& b is None ==> r.delivered == Seq::<u8>::empty()
    &&& x.known == (r.history is Some)
    &&& match w {
        Some(h) => h.wf() && r.history == Some(h.seq()),
        None => r.history is None,
    }
}

/// One place of the table.
struct Place {
    line: Line,
    /// The tokens of the step's chain, for those that still read them from the run.
    token_ids: Option<History>,
    #[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "ghost: only proofs read it"))]
    slot: Ghost<Slot>,
}

/// What a place holds, with `b` beside it.
spec fn holds(f: Form, p: Place, b: Option<Beside>) -> bool {
    &&& p.line.generation == p.slot@.generation
    &&& match p.slot@.step {
        Some(r) => says(f, p.line, b, p.token_ids, r),
        None => p.line.kind is Free && !p.line.beside && b is None && p.token_ids is None,
    }
}

/// A live step that is made and lies in no slot yet. The generation of its line says nothing.
pub(super) struct UnplacedLiveStep {
    pub(super) line: Line,
    pub(super) beside: Option<Beside>,
    pub(super) token_ids: Option<History>,
    #[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "ghost: only proofs read it"))]
    pub(super) step: Ghost<LiveStep>,
}

impl UnplacedLiveStep {
    /// Its line says what the live step is.
    pub(super) open spec fn right(self, f: Form) -> bool {
        says(f, self.line, self.beside, self.token_ids, self.step@)
    }
}

/// The live step of a new request's root: its input, the tokens delivered to its client before, and
/// no token taken in.
pub(super) fn new_live_root(f: Form, req: ReqId, token_ids: Vec<u8>, delivered: Vec<u8>) -> (n:
    UnplacedLiveStep)
    ensures
        n.right(f),
        n.step@ == (LiveStep {
            req,
            root: Some(token_ids@),
            history: Some(Seq::<u8>::empty()),
            input_done: false,
            step: None,
            input: token_ids@,
            chain: Seq::empty(),
            fed: None,
            delivered: delivered@,
            owes: delivered@.len() > 0,
            nums: LiveStepCounts {
                number: None,
                parents: None,
                len: Some(0),
                stage: None,
                input_rows: Some(0),
            },
        }),
{
    let ghost input = token_ids@;
    let line = Line {
        req: req.0,
        len: 0,
        input_rows: 0,
        kind: InSlot::Root,
        known: true,
        beside: true,
        owes: !delivered.is_empty(),
        ..Line::free(0)
    };
    let ghost step = LiveStep {
        req,
        root: Some(input),
        history: Some(Seq::<u8>::empty()),
        input_done: false,
        step: None,
        input,
        chain: Seq::empty(),
        fed: None,
        delivered: delivered@,
        owes: delivered@.len() > 0,
        nums: LiveStepCounts {
            number: None,
            parents: None,
            len: Some(0),
            stage: None,
            input_rows: Some(0),
        },
    };
    let delivered = if delivered.is_empty() {
        assert(delivered@ =~= Seq::<u8>::empty());
        None
    } else {
        Some(Arc::new(delivered))
    };
    let beside = Beside {
        root: Some(Arc::new(token_ids)),
        delivered,
        parents: Vec::new(),
        fed: Vec::new(),
    };
    UnplacedLiveStep {
        line,
        beside: Some(beside),
        token_ids: Some(History::empty()),
        step: Ghost(step),
    }
}

/// What a new step takes in: its request, the tokens of its chain, whether they are all of the
/// input, its fed token, and how many tokens of the input they are.
pub(super) struct TakenIn<'t> {
    pub(super) req: ReqId,
    pub(super) token_ids: Option<History>,
    pub(super) done: bool,
    pub(super) fed: Option<&'t [u8]>,
    pub(super) input_rows: Option<usize>,
    /// The run has still to take in delivered tokens after it.
    pub(super) owes: bool,
}

/// A step's number and its parents', one per edge: in the form of a line, or as a list where a line
/// has no room.
pub(super) struct Numbers {
    pub(super) number: usize,
    pub(super) inline_parents: [usize; INLINE_EDGES],
    pub(super) spilled_parents: Vec<Option<usize>>,
    #[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "ghost: only proofs read it"))]
    pub(super) parent_numbers: Ghost<Seq<Option<usize>>>,
}

impl Numbers {
    /// The numbers encode the parents `parent_numbers`.
    pub(super) open spec fn right(self, f: Form) -> bool {
        &&& self.parent_numbers@.len() == f.edges
        &&& if f.wide {
            self.spilled_parents@ == self.parent_numbers@
        } else {
            forall|e: int|
                0 <= e < f.edges ==> #[trigger] self.parent_numbers@[e] == (
                if self.inline_parents@[e] < self.number {
                    Some(self.inline_parents@[e])
                } else {
                    None
                })
        }
    }
}

/// The live step that a new step becomes. `is`: its name, its request's input and its chain, which
/// no line says.
pub(super) fn new_live_step(
    f: &Form,
    t: TakenIn<'_>,
    kind: InSlot,
    len: Option<usize>,
    numbers: Option<Numbers>,
    Ghost(is): Ghost<(StepId, Seq<u8>, Seq<StepId>)>,
) -> (n: UnplacedLiveStep)
    requires
        !(kind is Free) && !(kind is Root),
        f.wide == (f.edges > INLINE_EDGES || f.width > HERE),
        t.token_ids matches Some(h) ==> h.wf(),
        t.fed matches Some(b) ==> b@.len() == f.width,
        numbers matches Some(x) ==> x.right(*f),
    ensures
        n.right(*f),
        n.step@.root is None && n.step@.req == t.req && n.step@.input_done == t.done,
        n.step@.step == Some(is.0) && n.step@.input == is.1 && n.step@.chain == is.2,
        n.step@.history == (match t.token_ids {
            Some(h) => Some(h.seq()),
            None => None,
        }),
        n.step@.fed == (match t.fed {
            Some(b) => Some(b@),
            None => None,
        }),
        n.step@.delivered == Seq::<u8>::empty() && n.step@.owes == t.owes,
        n.step@.nums.stage == f.stage_of(kind),
        n.step@.nums.len matches Some(x) ==> len == Some(x),
        n.step@.nums.input_rows matches Some(x) ==> t.input_rows == Some(x),
        match numbers {
            Some(x) => n.step@.nums.number == Some(x.number) && n.step@.nums.parents == Some(
                x.parent_numbers@,
            ),
            None => n.step@.nums.number is None && n.step@.nums.parents is None,
        },
{
    let (fed, fed_far) = fed_in(f, t.fed);
    let (len, input_rows) = (count(len), count(t.input_rows));
    let ghost parent_numbers = if numbers is Some {
        Some(numbers->0.parent_numbers@)
    } else {
        None
    };
    let ghost history = if t.token_ids is Some {
        Some(t.token_ids->0.seq())
    } else {
        None
    };
    let numbered = numbers.is_some();
    let (number, parents, spilled_parents) = match numbers {
        Some(x) => (x.number, x.inline_parents, x.spilled_parents),
        None => (0, [0;INLINE_EDGES], Vec::new()),
    };
    let line = Line {
        generation: 0,
        req: t.req.0,
        number,
        parents,
        fed,
        len,
        input_rows,
        kind,
        done: t.done,
        known: t.token_ids.is_some(),
        was_fed: t.fed.is_some(),
        numbered,
        beside: f.wide,
        owes: t.owes,
    };
    let beside = if f.wide {
        Some(Beside { root: None, delivered: None, parents: spilled_parents, fed: fed_far })
    } else {
        None
    };
    let ghost step = LiveStep {
        req: t.req,
        root: None,
        history,
        input_done: t.done,
        step: Some(is.0),
        input: is.1,
        chain: is.2,
        fed: match t.fed {
            Some(b) => Some(b@),
            None => None,
        },
        delivered: Seq::empty(),
        owes: t.owes,
        nums: LiveStepCounts {
            number: line.number_of(),
            parents: parent_numbers,
            len: decoded_count(len),
            stage: f.stage_of(kind),
            input_rows: decoded_count(input_rows),
        },
    };
    UnplacedLiveStep { line, beside, token_ids: t.token_ids, step: Ghost(step) }
}

/// The live steps that the entries of `v` stand for.
pub(super) open spec fn live_steps_in(v: Seq<UnplacedLiveStep>) -> Seq<LiveStep> {
    v.map_values(|n: UnplacedLiveStep| n.step@)
}

/// The table: a place for each slot. A step whose line says all of it is written with one write of
/// one place.
pub(super) struct Lines {
    places: Vec<Place>,
    beside: Vec<Option<Beside>>,
    form: Form,
}

impl View for Lines {
    type V = Seq<Slot>;

    closed spec fn view(&self) -> Seq<Slot> {
        slots_of(self.places@)
    }
}

/// What is in each place.
spec fn slots_of(places: Seq<Place>) -> Seq<Slot> {
    places.map_values(|p: Place| p.slot@)
}

/// Place `k` becomes `p`, as one step.
#[inline]
#[allow(clippy::ptr_arg, reason = "Verus says of a write into a list, and not of one into a slice, that it does not unwind")]
fn set_place(places: &mut Vec<Place>, k: usize, p: Place)
    requires
        k < old(places)@.len(),
    ensures
        final(places)@ == old(places)@.update(k as int, p),
    no_unwind
{
    places[k] = p;
}

impl Lines {
    /// Each line says what its slot holds.
    #[verifier::type_invariant]
    spec fn wf(self) -> bool {
        &&& self.beside@.len() == self.places@.len()
        &&& self.form.wide == (self.form.edges > INLINE_EDGES || self.form.width > HERE)
        &&& forall|k: int|
            0 <= k < self.places@.len() ==> holds(
                self.form,
                #[trigger] self.places@[k],
                self.beside@[k],
            )
    }

    /// What its lines are read with.
    pub(super) closed spec fn form(&self) -> Form {
        self.form
    }

    /// The line of slot `k`.
    pub(super) closed spec fn line(&self, k: int) -> Line {
        self.places@[k].line
    }

    /// No slot.
    pub(super) fn new(form: Form) -> (t: Lines)
        requires
            form.wide == (form.edges > INLINE_EDGES || form.width > HERE),
        ensures
            t@ == Seq::<Slot>::empty() && t.form() == form,
    {
        let t = Lines { places: Vec::new(), beside: Vec::new(), form };
        assert(t@ =~= Seq::<Slot>::empty());
        t
    }

    /// [`Lines::form`], executable.
    pub(super) fn read_layout(&self) -> (f: Form)
        ensures
            f == self.form() && f.wide == (f.edges > INLINE_EDGES || f.width > HERE),
    {
        proof {
            use_type_invariant(self);
        }
        self.form
    }

    /// How many slots there are.
    #[allow(clippy::len_without_is_empty, reason = "nobody asks whether a run has no slot")]
    pub(super) fn len(&self) -> (n: usize)
        ensures
            n == self@.len(),
    {
        proof {
            use_type_invariant(self);
        }
        self.places.len()
    }

    /// The generation of slot `k`.
    pub(super) fn generation(&self, k: usize) -> (g: u64)
        requires
            k < self@.len(),
        ensures
            g == self@[k as int].generation,
    {
        proof {
            use_type_invariant(self);
        }
        self.places[k].line.generation
    }

    /// The line of what is in slot `k` at the generation `generation`: one array access.
    pub(super) fn at(&self, k: usize, generation: u64) -> (r: Option<&Line>)
        ensures
            match r {
                Some(x) => k < self@.len() && self@[k as int].generation == generation
                    && self@[k as int].step is Some && *x == self.line(k as int),
                None => k < self@.len() && self@[k as int].generation == generation
                    ==> self@[k as int].step is None,
            },
            r matches Some(x) ==> self.line_matches_step(*x, self@[k as int].step->0),
    {
        proof {
            use_type_invariant(self);
        }
        if k >= self.places.len() {
            return None;
        }
        let x = &self.places[k].line;
        if x.generation != generation {
            return None;
        }
        match x.kind {
            InSlot::Free => None,
            _ => Some(x),
        }
    }

    /// What a line by itself says of its step.
    pub(super) open spec fn line_matches_step(&self, x: Line, r: LiveStep) -> bool {
        &&& !(x.kind is Free) && (x.kind is Root) == (r.root is Some)
        &&& x.req == r.req.0 && x.done == r.input_done && x.owes == r.owes
        &&& self.form().stage_of(x.kind) == r.nums.stage
        &&& decoded_count(x.len) == r.nums.len && decoded_count(x.input_rows) == r.nums.input_rows
        &&& x.number_of() == r.nums.number && x.numbered == (r.nums.parents is Some)
        &&& x.was_fed == (r.fed is Some) && x.known == (r.history is Some)
    }

    /// The parent on edge `e` of the step in slot `k`, whose parents are known.
    pub(super) fn parent(&self, k: usize, e: usize) -> (p: Option<usize>)
        requires
            k < self@.len(),
            self@[k as int].step matches Some(r) && r.nums.parents matches Some(ps) && e < ps.len(),
        ensures
            p == self@[k as int].step->0.nums.parents->0[e as int],
    {
        proof {
            use_type_invariant(self);
            assert(holds(self.form, self.places@[k as int], self.beside@[k as int]));
        }
        if self.form.wide {
            let Some(b) = &self.beside[k] else { return vstd::pervasive::unreached() };
            return b.parents[e];
        }
        let x = &self.places[k].line;
        if x.parents[e] < x.number {
            Some(x.parents[e])
        } else {
            None
        }
    }

    /// The parents of the step in slot `k`, one per edge, when they are known.
    pub(super) fn parents(&self, k: usize) -> (ps: Option<Few<Option<usize>>>)
        requires
            k < self@.len(),
            self@[k as int].step is Some,
        ensures
            match ps {
                Some(p) => self@[k as int].step->0.nums.parents == Some(p@),
                None => self@[k as int].step->0.nums.parents is None,
            },
    {
        proof {
            use_type_invariant(self);
            assert(holds(self.form, self.places@[k as int], self.beside@[k as int]));
        }
        if !self.places[k].line.numbered {
            return None;
        }
        let ghost all = self@[k as int].step->0.nums.parents->0;
        let mut r: Few<Option<usize>> = Few::new();
        let mut e: usize = 0;
        while e < self.form.edges
            invariant
                k < self@.len(),
                self@[k as int].step matches Some(r) && r.nums.parents == Some(all),
                all.len() == self.form.edges,
                e <= self.form.edges,
                r@ =~= all.subrange(0, e as int),
            decreases self.form.edges - e,
        {
            r.push(self.parent(k, e));
            e += 1;
        }
        proof {
            assert(all.subrange(0, all.len() as int) =~= all);
        }
        Some(r)
    }

    /// The token that the engine fed at the step in slot `k`.
    pub(super) fn fed(&self, k: usize) -> (r: Option<&[u8]>)
        requires
            k < self@.len(),
            self@[k as int].step is Some,
        ensures
            match r {
                Some(b) => self@[k as int].step->0.fed == Some(b@),
                None => self@[k as int].step->0.fed is None,
            },
    {
        proof {
            use_type_invariant(self);
            assert(holds(self.form, self.places@[k as int], self.beside@[k as int]));
        }
        let x = &self.places[k].line;
        if !x.was_fed {
            return None;
        }
        if self.form.wide {
            let Some(b) = &self.beside[k] else { return vstd::pervasive::unreached() };
            return Some(b.fed.as_slice());
        }
        Some(slice_subrange(array_as_slice(&x.fed), 0, self.form.width))
    }

    /// The tokens delivered to the client before the later run whose root is in slot `k`. `None`:
    /// there are none.
    pub(super) fn delivered_tokens(&self, k: usize) -> (r: Option<&Arc<Vec<u8>>>)
        requires
            k < self@.len(),
            self@[k as int].step is Some,
        ensures
            r matches Some(w) ==> self@[k as int].step->0.delivered == w@
                && self@[k as int].step->0.root is Some,
            r is None ==> self@[k as int].step->0.delivered == Seq::<u8>::empty(),
    {
        proof {
            use_type_invariant(self);
            assert(holds(self.form, self.places@[k as int], self.beside@[k as int]));
        }
        if !self.places[k].line.beside {
            return None;
        }
        match &self.beside[k] {
            Some(b) => match &b.delivered {
                Some(w) => Some(w),
                None => None,
            },
            None => None,
        }
    }

    /// The input of the request whose root is in slot `k`.
    pub(super) fn root(&self, k: usize) -> (r: Option<&Arc<Vec<u8>>>)
        requires
            k < self@.len(),
            self@[k as int].step is Some,
        ensures
            match r {
                Some(w) => self@[k as int].step->0.root == Some(w@),
                None => self@[k as int].step->0.root is None,
            },
    {
        proof {
            use_type_invariant(self);
            assert(holds(self.form, self.places@[k as int], self.beside@[k as int]));
        }
        if !self.places[k].line.beside {
            return None;
        }
        match &self.beside[k] {
            Some(b) => match &b.root {
                Some(w) => Some(w),
                None => None,
            },
            None => None,
        }
    }

    /// The tokens of the chain of the step in slot `k`.
    pub(super) fn token_ids(&self, k: usize) -> (r: Option<&History>)
        requires
            k < self@.len(),
            self@[k as int].step is Some,
        ensures
            match r {
                Some(h) => h.wf() && self@[k as int].step->0.history == Some(h.seq()),
                None => self@[k as int].step->0.history is None,
            },
    {
        proof {
            use_type_invariant(self);
            assert(holds(self.form, self.places@[k as int], self.beside@[k as int]));
        }
        match &self.places[k].token_ids {
            Some(h) => Some(h),
            None => None,
        }
    }

    /// Whether something lies beside the line in slot `k`.
    fn has_beside(&self, k: usize) -> (b: bool)
        requires
            k < self@.len(),
        ensures
            b == self.line(k as int).beside,
    {
        self.places[k].line.beside
    }

    /// Writes one place, where nothing lies beside the old line or the new one.
    #[inline]
    fn write(&mut self, k: usize, p: Place)
        requires
            k < old(self)@.len(),
            !old(self).line(k as int).beside,
            holds(old(self).form(), p, None),
        ensures
            final(self).form() == old(self).form(),
            final(self)@ == old(self)@.update(k as int, p.slot@),
        no_unwind
    {
        proof {
            use_type_invariant(&*self);
            let old_beside = self.beside@[k as int];
            assert(holds(self.form, self.places@[k as int], old_beside));
            assert(old_beside is None);
            let after = self.places@.update(k as int, p);
            assert(slots_of(after) =~= slots_of(self.places@).update(k as int, p.slot@));
            assert forall|j: int| 0 <= j < after.len() implies holds(
                self.form,
                #[trigger] after[j],
                self.beside@[j],
            ) by {
                if j != k {
                    assert(after[j] == self.places@[j]);
                }
            }
        }
        set_place(&mut self.places, k, p);
    }

    /// Whether a step of one token can go on from the one in slot `k` and be written in its line
    /// alone.
    pub(super) fn goes_on(&self, k: usize) -> (b: bool)
        requires
            k < self@.len(),
            self@[k as int].step is Some,
        ensures
            b ==> !self.form().wide && self@[k as int].step->0.nums.number is Some,
    {
        proof {
            use_type_invariant(self);
            assert(holds(self.form, self.places@[k as int], self.beside@[k as int]));
        }
        !self.form.wide && self.places[k].line.numbered
    }

    /// **The step `number`, fed `token_id`, after the one in slot `from`, written into slot `k`**:
    /// one line is read and one is written. `k` may be `from`.
    #[inline]
    #[allow(clippy::manual_map, reason = "Verus has no specification for Option::map with a closure")]
    pub(super) fn write_fed_token(
        &mut self,
        k: usize,
        generation: u64,
        from: usize,
        number: usize,
        token_id: &[u8],
        Ghost(step): Ghost<LiveStep>,
    )
        requires
            k < old(self)@.len() && from < old(self)@.len(),
            !old(self).form().wide && old(self).form().input < old(self).form().edges,
            old(self)@[k as int].step matches Some(r) ==> r.root is None,
            old(self)@[from as int].step matches Some(was) && goes_on(
                old(self).form(),
                was,
                number,
                step,
            ) && step.fed == Some(token_id@),
        ensures
            final(self).form() == old(self).form(),
            final(self)@ == old(self)@.update(k as int, Slot { generation, step: Some(step) }),
    {
        proof {
            use_type_invariant(&*self);
            assert(holds(self.form, self.places@[k as int], self.beside@[k as int]));
            assert(holds(self.form, self.places@[from as int], self.beside@[from as int]));
        }
        let was = &self.places[from];
        let mut parents = [number;INLINE_EDGES];
        parents[self.form.input] = was.line.number;
        let line = Line {
            generation,
            req: was.line.req,
            number,
            parents,
            fed: here(token_id),
            len: if was.line.len < NO_COUNT - 1 {
                was.line.len + 1
            } else {
                NO_COUNT
            },
            input_rows: NO_COUNT,
            kind: InSlot::Later,
            done: true,
            known: was.line.known,
            was_fed: true,
            numbered: true,
            beside: false,
            // This token comes after an output, so the run owes none.
            owes: false,
        };
        let token_ids = match &was.token_ids {
            Some(h) => Some(h.then(token_id)),
            None => None,
        };
        self.write(
            k,
            Place { line, token_ids, slot: Ghost(Slot { generation, step: Some(step) }) },
        );
    }

    /// One slot more, with nothing in it.
    pub(super) fn grow(&mut self)
        ensures
            final(self).form() == old(self).form(),
            final(self)@ == old(self)@.push(Slot { generation: 0, step: None }),
    {
        let t = self.take();
        let p = Place {
            line: Line::free(0),
            token_ids: None,
            slot: Ghost(Slot { generation: 0, step: None }),
        };
        proof {
            use_type_invariant(&t);
            assert(slots_of(t.places@.push(p)) =~= slots_of(t.places@).push(p.slot@));
        }
        let (mut places, mut beside, form) = (t.places, t.beside, t.form);
        places.push(p);
        beside.push(None);
        *self = Lines { places, beside, form };
    }

    /// Moves the table out, so that its parts can be changed and put together again.
    fn take(&mut self) -> (t: Lines)
        ensures
            t == *old(self),
            final(self).form() == old(self).form(),
    {
        proof {
            use_type_invariant(&*self);
        }
        let mut t = Lines { places: Vec::new(), beside: Vec::new(), form: self.form };
        core::mem::swap(self, &mut t);
        t
    }

    /// Writes one place and what lies beside it.
    fn write_both(&mut self, k: usize, p: Place, b: Option<Beside>)
        requires
            k < old(self)@.len(),
            holds(old(self).form(), p, b),
        ensures
            final(self).form() == old(self).form(),
            final(self)@ == old(self)@.update(k as int, p.slot@),
    {
        let t = self.take();
        proof {
            use_type_invariant(&t);
            assert(slots_of(t.places@.update(k as int, p)) =~= slots_of(t.places@).update(
                k as int,
                p.slot@,
            ));
        }
        let (mut places, mut beside, form) = (t.places, t.beside, t.form);
        places.set(k, p);
        beside.set(k, b);
        *self = Lines { places, beside, form };
    }

    /// Puts `n` into slot `k`, over what is there.
    #[inline]
    pub(super) fn put(&mut self, k: usize, generation: u64, n: UnplacedLiveStep)
        requires
            k < old(self)@.len(),
            n.right(old(self).form()),
        ensures
            final(self).form() == old(self).form(),
            final(self)@ == old(self)@.update(k as int, Slot { generation, step: Some(n.step@) }),
    {
        let mut line = n.line;
        line.generation = generation;
        let p = Place {
            line,
            token_ids: n.token_ids,
            slot: Ghost(Slot { generation, step: Some(n.step@) }),
        };
        // Most often neither the step that was here nor the new one has anything beside its line,
        // and nothing is read or written there.
        if self.has_beside(k) || line.beside {
            self.write_both(k, p, n.beside);
        } else {
            self.write(k, p);
        }
    }

    /// One slot more, with `n` in it.
    pub(super) fn push(&mut self, n: UnplacedLiveStep)
        requires
            n.right(old(self).form()),
        ensures
            final(self).form() == old(self).form(),
            final(self)@ == old(self)@.push(Slot { generation: 0, step: Some(n.step@) }),
    {
        let t = self.take();
        let mut line = n.line;
        line.generation = 0;
        let p = Place {
            line,
            token_ids: n.token_ids,
            slot: Ghost(Slot { generation: 0, step: Some(n.step@) }),
        };
        proof {
            use_type_invariant(&t);
            assert(slots_of(t.places@.push(p)) =~= slots_of(t.places@).push(p.slot@));
        }
        let (mut places, mut beside, form) = (t.places, t.beside, t.form);
        places.push(p);
        beside.push(n.beside);
        *self = Lines { places, beside, form };
    }

    /// Empties slot `k`.
    #[inline]
    pub(super) fn clear(&mut self, k: usize, generation: u64)
        requires
            k < old(self)@.len(),
        ensures
            final(self).form() == old(self).form(),
            final(self)@ == old(self)@.update(k as int, Slot { generation, step: None }),
    {
        let p = Place {
            line: Line::free(generation),
            token_ids: None,
            slot: Ghost(Slot { generation, step: None }),
        };
        if self.has_beside(k) {
            self.write_both(k, p, None);
        } else {
            self.write(k, p);
        }
    }

    /// The step in slot `k` was fed `token_id`, and the tokens of its chain are `token_ids`.
    pub(super) fn learn(&mut self, k: usize, token_id: &[u8], token_ids: History)
        requires
            k < old(self)@.len(),
            old(self)@[k as int].step matches Some(r) && r.fed is Some && r.root is None,
            token_id@.len() == old(self).form().width,
            token_ids.wf(),
        ensures
            final(self).form() == old(self).form(),
            final(self)@ == old(self)@.update(
                k as int,
                Slot {
                    step: Some(
                        LiveStep {
                            history: Some(token_ids.seq()),
                            fed: Some(token_id@),
                            ..old(self)@[k as int].step->0
                        },
                    ),
                    ..old(self)@[k as int]
                },
            ),
    {
        proof {
            use_type_invariant(&*self);
            assert(holds(self.form, self.places@[k as int], self.beside@[k as int]));
        }
        let ghost was = self@[k as int];
        let mut line = self.places[k].line;
        line.known = true;
        let ghost step = LiveStep {
            history: Some(token_ids.seq()),
            fed: Some(token_id@),
            ..was.step->0
        };
        let slot = Ghost(Slot { step: Some(step), ..was });
        if self.form.wide {
            let Some(b) = &self.beside[k] else { return vstd::pervasive::unreached() };
            let b = Beside {
                root: None,
                delivered: None,
                parents: slice_to_vec(b.parents.as_slice()),
                fed: slice_to_vec(token_id),
            };
            self.write_both(k, Place { line, token_ids: Some(token_ids), slot }, Some(b));
        } else {
            line.fed = here(token_id);
            self.write(k, Place { line, token_ids: Some(token_ids), slot });
        }
    }
}

/// The token that a step was fed, in the place that a line has for it, or as a list where it has
/// none.
fn fed_in(f: &Form, fed: Option<&[u8]>) -> (r: ([u8; HERE], Vec<u8>))
    requires
        f.wide || f.width <= HERE,
        fed matches Some(b) ==> b@.len() == f.width,
    ensures
        fed matches Some(b) ==> (if f.wide {
            r.1@ == b@
        } else {
            r.0@.subrange(0, f.width as int) == b@
        }),
{
    match fed {
        Some(b) => if f.wide {
            ([0;HERE], slice_to_vec(b))
        } else {
            (here(b), Vec::new())
        },
        None => ([0;HERE], Vec::new()),
    }
}

/// The count after `n`, while a line has room for it.
pub(super) open spec fn next_of(n: Option<usize>) -> Option<usize> {
    match n {
        Some(x) if x + 1 < NO_COUNT => Some((x + 1) as usize),
        _ => None,
    }
}

/// **`r` is the live step `number`, which was fed its token after the step `was`** on the input
/// edge, and follows no step on any other edge.
pub(super) open spec fn goes_on(f: Form, was: LiveStep, number: usize, r: LiveStep) -> bool {
    &&& r.root is None && r.req == was.req && r.input_done && !r.owes && r.delivered == Seq::<
        u8,
    >::empty()
    &&& r.history == (match was.history {
        Some(h) => Some(h + r.fed->0),
        None => None,
    })
    &&& r.fed is Some && r.fed->0.len() == f.width
    &&& r.nums.number == Some(number) && r.nums.len == next_of(was.nums.len) && r.nums.stage
        == Some(f.stage) && r.nums.input_rows is None
    &&& was.nums.number is Some && was.nums.number->0 < number
    &&& r.nums.parents is Some && r.nums.parents->0.len() == f.edges
    &&& forall|e: int|
        0 <= e < f.edges ==> #[trigger] r.nums.parents->0[e] == (if e == f.input {
            was.nums.number
        } else {
            None
        })
}

/// The bytes `b`, few enough for a line, in the place that a line has for them.
fn here(b: &[u8]) -> (a: [u8; HERE])
    requires
        b@.len() <= HERE,
    ensures
        a@.subrange(0, b@.len() as int) == b@,
{
    let mut a = [0u8;HERE];
    let mut i: usize = 0;
    while i < b.len()
        invariant
            i <= b@.len() <= HERE,
            a@.subrange(0, i as int) =~= b@.subrange(0, i as int),
        decreases b@.len() - i,
    {
        a[i] = b[i];
        i += 1;
    }
    proof {
        assert(b@.subrange(0, b@.len() as int) =~= b@);
    }
    a
}

} // verus!
const _: () = assert!(
    size_of::<Line>() == 64 && align_of::<Line>() == 64,
    "a live step's row is one line of memory"
);
