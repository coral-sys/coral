//! What a slot of a launch is given: a buffer or a view with its sign, a number, a word, a struct
//! of these; each says what the core's slot is, and which views stand on its line.
use crate::contract::*;
use crate::boxes::*;
use crate::buffer::*;
use crate::num::*;
use crate::num::add;
use crate::said::*;
use crate::table::MapElem;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use vstd::prelude::*;
use vstd::string::*;
use vstd::view::View as _;

verus! {

/// What a slot is given.
pub struct SlotGiven {
    pub(crate) arg: SlotArg,
    pub(crate) reads: Vec<ViewOf>,
    pub(crate) writes: Vec<ViewOf>,
}

/// The word of a slot.
pub enum SlotArg {
    /// The address so many bytes into a buffer.
    Pointer(Buf, Num),
    /// The same, said `as` of another format, which the buffer has here: for a parameter alone of
    /// which the build says what it points to.
    As(Buf, Num),
    /// A number.
    Number(Num),
    /// The same, as a tensor map with these sizes, the innermost first.
    Map(Buf, Num, Vec<Num>),
    /// A struct by value: its fields, each by its name.
    Fields(Vec<(String, SlotArg)>),
    /// A word of so many bytes, as it is.
    Bits(i64, u64),
    /// A null pointer.
    Null,
}

impl SlotArg {
    /// The core's slot, for a parameter that takes `takes`.
    // verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
    // verus-lint: allow(closed-by-default-owed): one case for each kind of slot, without a quantifier: the solver has nothing to look for in it
    pub open spec fn core(self, takes: ParamTakes) -> ArgSlot {
        match self {
            SlotArg::Pointer(x, n) | SlotArg::As(x, n) | SlotArg::Map(x, n, _) => if holds_nothing(
                x,
            ) {
                ArgSlot::Null
            } else {
                ArgSlot::Ptr { buffer: BufferId(x.ix.0 as nat), offset: n.sum() }
            },
            SlotArg::Number(n) => ArgSlot::Scalar { value: n.sum(), width: takes.width() },
            SlotArg::Bits(word, _) => ArgSlot::Scalar {
                value: constant(word as int),
                width: takes.width(),
            },
            SlotArg::Null | SlotArg::Fields(_) => ArgSlot::Null,
        }
    }
}

impl SlotArg {
    /// Its number was not refused.
    // verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
    pub open spec fn fine(self) -> bool {
        match self {
            SlotArg::Pointer(_, n)
            | SlotArg::As(_, n)
            | SlotArg::Number(n)
            | SlotArg::Map(_, n, _) => n.ok(),
            _ => true,
        }
    }
}

impl ParamTakes {
    /// The bytes of a number.
    // verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
    pub open spec fn width(self) -> nat {
        match self {
            ParamTakes::Number { width, .. } => width as nat,
            ParamTakes::Bits(width) => width as nat,
            _ => 0,
        }
    }
}

impl SlotGiven {
    /// Its word.
    // verus-lint: allow(no-new-open-spec): what a word means, for the proofs of the other modules of this crate; outside it stays closed
    pub open(crate) spec fn arg(self) -> SlotArg {
        self.arg
    }

    /// The views on its line that the launch reads, or writes.
    // verus-lint: allow(no-new-open-spec): what a word means, for the proofs of the other modules of this crate; outside it stays closed
    pub open(crate) spec fn views(self, written: bool) -> Seq<View> {
        cores(
            if written {
                self.writes@
            } else {
                self.reads@
            },
            written,
        )
    }

    /// Nothing of it was refused.
    // verus-lint: allow(no-new-open-spec): what a word means, for the proofs of the other modules of this crate; outside it stays closed
    pub open(crate) spec fn fine(self) -> bool {
        self.arg.fine() && self.views_fine()
    }

    /// None of its views was refused.
    // verus-lint: allow(no-new-open-spec): what a word means, for the proofs of the other modules of this crate; outside it stays closed
    pub open(crate) spec fn views_fine(self) -> bool {
        all_fine(self.reads@) && all_fine(self.writes@)
    }

    /// It is the address of `x`, and the launch reads the views `reads` and writes the views
    /// `writes`.
    // verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
    pub open spec fn points(self, x: Buf, reads: Seq<ViewOf>, writes: Seq<ViewOf>) -> bool {
        &&& self.arg() matches SlotArg::Pointer(b, n) && b == x && (n.ok() ==> stands_for(
            0i32,
            n.sum(),
        ))
        &&& self.views(false) == cores(reads, false)
        &&& self.views(true) == cores(writes, true)
    }

    /// `a` is its word, and no view stands on its line.
    // verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
    pub open spec fn is_alone(self, a: SlotArg) -> bool {
        &&& self.arg() == a
        &&& self.views(false) == Seq::<View>::empty()
        &&& self.views(true) == Seq::<View>::empty()
    }
}

impl NamedSlot {
    /// The parameter that it names.
    // verus-lint: allow(no-new-open-spec): what a word means, for the proofs of the other modules of this crate; outside it stays closed
    pub open(crate) spec fn name(self) -> Seq<char> {
        self.name@
    }

    /// What it is given.
    // verus-lint: allow(no-new-open-spec): what a word means, for the proofs of the other modules of this crate; outside it stays closed
    pub open(crate) spec fn given(self) -> SlotGiven {
        self.given
    }
}

/// `arg` without a view.
fn alone(arg: SlotArg) -> (r: SlotGiven)
    ensures
        r.is_alone(arg),
{
    let r = SlotGiven { arg, reads: Vec::new(), writes: Vec::new() };
    proof {
        assert(r.views(false) =~= Seq::empty());
        assert(r.views(true) =~= Seq::empty());
    }
    r
}

/// A slot of a launch, by the name of the build's parameter.
pub struct NamedSlot {
    pub(crate) name: String,
    pub(crate) given: SlotGiven,
}

/// What a slot may be given.
pub trait IntoGiven: Sized {
    /// `r` is what it gives.
    spec fn gives(self, r: SlotGiven) -> bool;

    /// It, with the views that stand on its line.
    fn given(self) -> (r: SlotGiven)
        ensures
            self.gives(r),
    ;
}

impl IntoGiven for SlotGiven {
    // verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
    open spec fn gives(self, r: SlotGiven) -> bool {
        r == self
    }

    fn given(self) -> SlotGiven {
        self
    }
}

/// A pointer without a view: what the launch does there is said by `reads_at` and `writes_at`.
impl IntoGiven for Buf {
    // verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
    open spec fn gives(self, r: SlotGiven) -> bool {
        exists|n: Num|
            (n.ok() ==> stands_for(0i32, n.sum())) && #[trigger] r.is_alone(
                SlotArg::Pointer(self, n),
            )
    }

    fn given(self) -> SlotGiven {
        alone(SlotArg::Pointer(self, num_of(0i32)))
    }
}

impl IntoGiven for Num {
    // verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
    open spec fn gives(self, r: SlotGiven) -> bool {
        r.is_alone(SlotArg::Number(self))
    }

    fn given(self) -> SlotGiven {
        alone(SlotArg::Number(self))
    }
}

impl IntoGiven for usize {
    // verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
    open spec fn gives(self, r: SlotGiven) -> bool {
        exists|n: Num|
            (n.ok() ==> stands_for(self, n.sum())) && #[trigger] r.is_alone(SlotArg::Number(n))
    }

    fn given(self) -> SlotGiven {
        alone(SlotArg::Number(num_of(self)))
    }
}

impl IntoGiven for i32 {
    // verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
    open spec fn gives(self, r: SlotGiven) -> bool {
        exists|n: Num|
            (n.ok() ==> stands_for(self, n.sum())) && #[trigger] r.is_alone(SlotArg::Number(n))
    }

    fn given(self) -> SlotGiven {
        alone(SlotArg::Number(num_of(self)))
    }
}

/// The pointer `x`, `n` bytes further on; the views that stand beside it stay.
pub fn plus_bytes<X: IntoGiven, N: IntoNum>(x: X, n: N) -> (r: SlotGiven)
    ensures
        exists|g: SlotGiven| #[trigger]
            x.gives(g) && r.views(false) == g.views(false) && r.views(true) == g.views(true) && (
            r.fine() ==> is_further(g, n, r)),
        !(r.arg() is Fields),
{
    proof {
        reveal(is_sum::<usize>);
    }
    let g = x.given();
    let ghost given = g;
    let SlotGiven { arg, reads, writes } = g;
    let arg = match arg {
        SlotArg::Pointer(x, m) => SlotArg::Pointer(x, add(m, n)),
        SlotArg::As(x, m) => SlotArg::As(x, add(m, n)),
        _ => SlotArg::Number(refused("bytes are added to a pointer")),
    };
    let r = SlotGiven { arg, reads, writes };
    assert(x.gives(given));
    r
}

/// A tensor map over what `x` points to, with these sizes, the innermost first; 0 is one that only
/// the launch knows. The views that stand beside it stay.
pub fn tmap<X: IntoGiven>(x: X, sizes: Vec<Num>) -> (r: SlotGiven)
    ensures
        r.fine() ==> exists|g: SlotGiven| #[trigger] x.gives(g) && is_map(g, sizes, r),
{
    let g = x.given();
    let ghost given = g;
    let SlotGiven { arg, reads, writes } = g;
    let arg = match arg {
        SlotArg::Pointer(x, m) => SlotArg::Map(x, m, sizes),
        SlotArg::As(x, m) => if matches!(x.usage, Usage::Pool)
            || matches!(
            x.format.elem,
            Some(MapElem::Tf32)
        ) {
            SlotArg::Map(x, m, sizes)
        } else {
            SlotArg::Number(
                refused(
                    "only a pool's pages have cells of several formats, a tensor map reads this buffer as it is, without `as`",
                ),
            )
        },
        // What was refused inside keeps its own reason.
        SlotArg::Number(n) => SlotArg::Number(
            refused(
                match n.why() {
                    Some(why) => why,
                    None => "a tensor map is over a buffer",
                },
            ),
        ),
        _ => SlotArg::Number(refused("a tensor map is over a buffer")),
    };
    let r = SlotGiven { arg, reads, writes };
    assert(x.gives(given));
    r
}

/// A null pointer.
pub fn null() -> (r: SlotGiven)
    ensures
        r.is_alone(SlotArg::Null),
{
    alone(SlotArg::Null)
}

/// The bits of an f32, or a flag.
pub trait IntoBits: Sized {
    /// They as a number.
    spec fn as_word(self) -> int;

    /// They as a number.
    fn word(self) -> (r: i64)
        ensures
            r == self.as_word(),
    ;
}

impl IntoBits for u32 {
    // verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
    open spec fn as_word(self) -> int {
        self as int
    }

    fn word(self) -> i64 {
        self as i64
    }
}

impl IntoBits for i32 {
    // verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
    open spec fn as_word(self) -> int {
        self as int
    }

    fn word(self) -> i64 {
        self as i64
    }
}

/// A word of 4 bytes, as it is.
pub fn bits<X: IntoBits>(x: X) -> (r: SlotGiven)
    ensures
        r.is_alone(SlotArg::Bits(x.as_word() as i64, 4)),
{
    alone(SlotArg::Bits(x.word(), 4))
}

/// A word of 8 bytes, as it is.
pub fn bits64(x: u64) -> (r: SlotGiven)
    ensures
        r.fine() ==> x <= i64::MAX && r.is_alone(SlotArg::Bits(x as i64, 8)),
{
    if x as u128 > i64::MAX as u128 {
        return alone(
            SlotArg::Number(
                refused("the first bit of this word is set, which no number of the plan holds"),
            ),
        );
    }
    alone(SlotArg::Bits(x as i64, 8))
}

/// A flag: 1 for yes.
impl IntoGiven for bool {
    // verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
    open spec fn gives(self, r: SlotGiven) -> bool {
        r.is_alone(
            SlotArg::Bits(
                if self {
                    1
                } else {
                    0
                },
                4,
            ),
        )
    }

    fn given(self) -> SlotGiven {
        bits(
            if self {
                1u32
            } else {
                0u32
            },
        )
    }
}

/// `x`, of which the launch reads the views `v`.
pub fn reads<X: IntoGiven, V: IntoViews>(x: X, v: V) -> (r: SlotGiven)
    ensures
        exists|g: SlotGiven| #[trigger]
            x.gives(g) && r.arg() == g.arg() && r.views(true) == g.views(true) && r.views(false)
                == g.views(false) + cores(v.in_order(), false),
{
    let mut r = x.given();
    let ghost g = r;
    let mut more = v.views();
    r.reads.append(&mut more);
    proof {
        assert(r.views(false) =~= g.views(false) + cores(v.in_order(), false));
        assert(x.gives(g));
    }
    r
}

/// `x`, of which the launch writes the views `v`.
pub fn writes<X: IntoGiven, V: IntoViews>(x: X, v: V) -> (r: SlotGiven)
    ensures
        exists|g: SlotGiven| #[trigger]
            x.gives(g) && r.arg() == g.arg() && r.views(false) == g.views(false) && r.views(true)
                == g.views(true) + cores(v.in_order(), true),
{
    let mut r = x.given();
    let ghost g = r;
    let mut more = v.views();
    r.writes.append(&mut more);
    proof {
        assert(r.views(true) =~= g.views(true) + cores(v.in_order(), true));
        assert(x.gives(g));
    }
    r
}

/// What a sign may stand before: a buffer, which is taken whole, or a view of one.
pub trait IntoShown: Sized {
    /// `v` is the view of `x` that is meant.
    spec fn shows(self, x: Buf, v: ViewOf) -> bool;

    /// The buffer, and the view of it.
    fn shown(self) -> (r: (Buf, ViewOf))
        ensures
            self.shows(r.0, r.1),
    ;
}

impl IntoShown for Buf {
    // verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
    open spec fn shows(self, x: Buf, v: ViewOf) -> bool {
        x == self && (v.ok() ==> shows_all(v.view(false), self))
    }

    fn shown(self) -> (Buf, ViewOf) {
        (self, all_rows(self))
    }
}

impl IntoShown for ViewOf {
    // verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
    open spec fn shows(self, x: Buf, v: ViewOf) -> bool {
        v == self
    }

    fn shown(self) -> (Buf, ViewOf) {
        (self.of, self)
    }
}

/// `x` is scratch without an element.
pub(crate) fn is_nothing(x: Buf) -> (r: bool)
    ensures
        r == holds_nothing(x),
{
    let none = match x.len {
        Some(n) => n == 0,
        None => false,
    };
    matches!(x.usage, Usage::Scratch) && (x.rows.most() == 0 || none)
}

/// The view `v` of `x`, if `x` holds anything.
pub(crate) fn shown_view(x: Buf, v: ViewOf) -> (r: Vec<ViewOf>)
    ensures
        r@ == shown_of(x, v),
{
    let mut r: Vec<ViewOf> = Vec::new();
    if !is_nothing(x) {
        r.push(v);
    }
    assert(r@ =~= shown_of(x, v));
    r
}

/// `&x`: the pointer, and the launch reads the view.
pub fn seen<X: IntoShown>(x: X) -> (r: SlotGiven)
    ensures
        exists|b: Buf, v: ViewOf| #[trigger]
            x.shows(b, v) && r.points(b, shown_of(b, v), Seq::empty()) && (r.views_fine()
                && !holds_nothing(b) ==> v.ok()),
{
    proof {
        reveal(all_fine);
    }
    let (b, v) = x.shown();
    let r = SlotGiven {
        arg: SlotArg::Pointer(b, num_of(0i32)),
        reads: shown_view(b, v),
        writes: Vec::new(),
    };
    proof {
        if r.views_fine() && !holds_nothing(b) {
            assert(r.reads@[0] == v);
        }
        assert(x.shows(b, v) && r.points(b, shown_of(b, v), Seq::empty()));
    }
    r
}

/// `&mut x`: the pointer, and the launch writes the view.
pub fn written<X: IntoShown>(x: X) -> (r: SlotGiven)
    ensures
        exists|b: Buf, v: ViewOf| #[trigger]
            x.shows(b, v) && r.points(b, Seq::empty(), shown_of(b, v)) && (r.views_fine()
                && !holds_nothing(b) ==> v.ok()),
{
    proof {
        reveal(all_fine);
    }
    let (b, v) = x.shown();
    let r = SlotGiven {
        arg: SlotArg::Pointer(b, num_of(0i32)),
        reads: Vec::new(),
        writes: shown_view(b, v),
    };
    proof {
        if r.views_fine() && !holds_nothing(b) {
            assert(r.writes@[0] == v);
        }
        assert(x.shows(b, v) && r.points(b, Seq::empty(), shown_of(b, v)));
    }
    r
}

/// The pointer, and the launch reads and writes the view.
pub fn both<X: IntoShown>(x: X) -> (r: SlotGiven)
    ensures
        exists|b: Buf, v: ViewOf| #[trigger]
            x.shows(b, v) && r.points(b, shown_of(b, v), shown_of(b, v)) && (r.views_fine()
                && !holds_nothing(b) ==> v.ok()),
{
    proof {
        reveal(all_fine);
    }
    let (b, v) = x.shown();
    let again = v.again();
    let ghost (one, two) = (v, again);
    let r = SlotGiven {
        arg: SlotArg::Pointer(b, num_of(0i32)),
        reads: shown_view(b, again),
        writes: shown_view(b, v),
    };
    proof {
        assert(cores(shown_of(b, two), false) =~= cores(shown_of(b, one), false));
        if r.views_fine() && !holds_nothing(b) {
            assert(r.writes@[0] == one);
        }
        assert(x.shows(b, one) && r.points(b, shown_of(b, one), shown_of(b, one)));
    }
    r
}

/// The slot `name`.
pub fn slot<X: IntoGiven>(name: &'static str, x: X) -> (r: NamedSlot)
    ensures
        r.name() == name@,
        x.gives(r.given()),
{
    NamedSlot { name: String::from_str(name), given: x.given() }
}

} // verus!
