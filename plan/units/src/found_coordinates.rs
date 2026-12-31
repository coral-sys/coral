//! **How a coordinate after the element is found from those before it.** A view of a port or an
//! output has more coordinates than (item, member, element): the request of a token, a page and a
//! place in it, a block and a place in it. Its guards fix them. There are two ways, and no name of
//! a table, a page or a block is in either:
//!
//! - *A quotient*: `per * x <= of < per * x + per`, where `of` reads the coordinates before `x`. A
//!   page is the place by the page's length; the place in the page is what is left, a quotient
//!   by 1.
//! - *An owner*: `list[x] <= of < list[x + 1]`, where the list never falls. The request of a token
//!   is the one whose starts hold it.
//!
//! **There is never a second one** (`lemma_found_once`), and **there is one**
//! (`lemma_found_there`): for a quotient always, by division; for an owner where the list begins at
//! or before `of` and ends behind it. `of` may load index words. They need a value there, or
//! nothing is found.
#[cfg(verus_keep_ghost)]
use crate::unit_pick::lemma_affine_prefix;
#[cfg(verus_keep_ghost)]
use coral_math::blocks::lemma_closed_count;
use coral_plan_ir::data::*;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::facts::At;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::div_mod::{lemma_fundamental_div_mod, lemma_mod_bound};
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- Statements
/// How coordinate `d` is found.
pub enum FoundData {
    /// `per * x <= of < per * x + per`.
    Quotient {
        /// How many places one value of the coordinate has.
        per: i64,
        /// The place, over the coordinates before `d`.
        of: AffineData,
    },
    /// `list[x] <= of < list[x + 1]`, for `x` below `up`.
    Owner {
        /// The place, over the coordinates before `d`.
        of: AffineData,
        /// The word of the list at entry `x`, over the one coordinate `x`.
        list: WordData,
        /// How many owners there are, over the parameters.
        up: LinearData,
    },
}

/// Entry `s` of the list.
// verus-lint: allow(no-new-open-spec): one word
pub open spec fn list_entry(list: WordData, m: Mem, args: Args, s: int) -> Option<int> {
    word_value(m, args, seq![s], list.den())
}

/// How many owners there are.
// verus-lint: allow(no-new-open-spec): one evaluation
pub open spec fn owners(up: LinearData, args: Args) -> Option<int> {
    eval_linear(args, Seq::empty(), up.den())
}

/// The list has a value at each owner and behind the last one, and never falls.
#[verifier::opaque]
pub open spec fn list_grows(list: WordData, up: LinearData, m: Mem, args: Args) -> bool {
    forall|s: int|
        #![trigger list_entry(list, m, args, s)]
        (owners(up, args) matches Some(n) && 0 <= s < n) ==> (list_entry(
            list,
            m,
            args,
            s,
        ) matches Some(a) && list_entry(list, m, args, s + 1) matches Some(b) && a <= b)
}

impl FoundData {
    /// The place whose quotient or owner the coordinate is.
    // verus-lint: allow(no-new-open-spec): one field
    pub open spec fn of(self) -> AffineData {
        match self {
            FoundData::Quotient { of, .. } => of,
            FoundData::Owner { of, .. } => of,
        }
    }

    /// It reads the coordinates before `d` alone.
    #[verifier::opaque]
    pub open spec fn reads_below(self, d: int) -> bool {
        &&& affine_dims_below(self.of().den(), d as nat)
        &&& self matches FoundData::Quotient { per, .. } ==> per > 0
        &&& self matches FoundData::Owner { up, .. } ==> linear_dims_below(up.den(), 0)
    }

    /// Coordinate `d` of the point is what this says.
    #[verifier::opaque]
    pub open spec fn says(self, d: int, x: At) -> bool {
        eval_affine(x.m, x.args, x.pt, self.of().den()) matches Some(v) && match self {
            FoundData::Quotient { per, .. } => per * x.pt[d] <= v < per * x.pt[d] + per,
            FoundData::Owner { list, up, .. } => {
                &&& owners(up, x.args) matches Some(n) && 0 <= x.pt[d] < n
                &&& list_entry(list, x.m, x.args, x.pt[d]) matches Some(a) && a <= v
                &&& list_entry(list, x.m, x.args, x.pt[d] + 1) matches Some(b) && v < b
            },
        }
    }

    /// The list of an owner never falls.
    // verus-lint: allow(no-new-open-spec): one implication
    pub open spec fn grows(self, m: Mem, args: Args) -> bool {
        self matches FoundData::Owner { list, up, .. } ==> list_grows(list, up, m, args)
    }

    /// There is a coordinate to be found: the place has a value, and a list begins at or before it
    /// and ends behind it.
    #[verifier::opaque]
    pub open spec fn reaches(self, x: At) -> bool {
        eval_affine(x.m, x.args, x.pt, self.of().den()) matches Some(v) && (
        self matches FoundData::Owner { list, up, .. } ==> {
            &&& owners(up, x.args) matches Some(n) && 0 <= n && (list_entry(
                list,
                x.m,
                x.args,
                n,
            ) matches Some(b) && v < b)
            &&& list_entry(list, x.m, x.args, 0) matches Some(a) && a <= v
        })
    }
}

// ---------------------------------------------------------------- Proofs
/// A list that never falls is ordered.
proof fn lemma_list_ordered(list: WordData, up: LinearData, m: Mem, args: Args, s: int, t: int)
    requires
        list_grows(list, up, m, args),
        owners(up, args) matches Some(n) && 0 <= s < t <= n,
    ensures
        list_entry(list, m, args, s) matches Some(a) && list_entry(list, m, args, t) matches Some(b)
            && a <= b,
    decreases t - s,
{
    reveal(list_grows);
    assert(list_entry(list, m, args, s) is Some);
    if t > s + 1 {
        lemma_list_ordered(list, up, m, args, s + 1, t);
    }
}

/// The owner of a place between the list's ends.
proof fn lemma_owner_there(
    list: WordData,
    up: LinearData,
    m: Mem,
    args: Args,
    v: int,
    n: int,
) -> (s: int)
    requires
        list_grows(list, up, m, args),
        owners(up, args) matches Some(u) && 0 <= n <= u,
        list_entry(list, m, args, 0) matches Some(a) && a <= v,
        list_entry(list, m, args, n) matches Some(b) && v < b,
    ensures
        0 <= s < n,
        list_entry(list, m, args, s) matches Some(a) && a <= v,
        list_entry(list, m, args, s + 1) matches Some(b) && v < b,
    decreases n,
{
    reveal(list_grows);
    if list_entry(list, m, args, n - 1)->Some_0 <= v {
        assert(list_entry(list, m, args, n - 1) is Some);
        n - 1
    } else {
        assert(n > 0);
        assert(list_entry(list, m, args, n - 1) is Some);
        lemma_owner_there(list, up, m, args, v, n - 1)
    }
}

/// Two owners of one place are one.
proof fn lemma_one_owner(list: WordData, up: LinearData, m: Mem, args: Args, v: int, a: int, b: int)
    requires
        list_grows(list, up, m, args),
        owners(up, args) matches Some(n) && 0 <= a < b < n,
        list_entry(list, m, args, a + 1) matches Some(z) && v < z,
        list_entry(list, m, args, b) matches Some(z) && z <= v,
    ensures
        false,
{
    if a + 1 < b {
        lemma_list_ordered(list, up, m, args, a + 1, b);
    }
}

/// **There is never a second one**: two points that agree before `d`, in one memory, agree at `d`.
pub proof fn lemma_found_once(f: FoundData, d: int, x: At, y: At)
    requires
        f.reads_below(d),
        0 <= d < x.pt.len() && d < y.pt.len(),
        x.m == y.m && x.args == y.args && f.grows(x.m, x.args),
        forall|k: int| 0 <= k < d ==> x.pt[k] == #[trigger] y.pt[k],
        f.says(d, x) && f.says(d, y),
    ensures
        x.pt[d] == y.pt[d],
{
    reveal(FoundData::says);
    reveal(FoundData::reads_below);
    lemma_affine_prefix(x.m, x.args, x.pt, y.pt, f.of().den(), d as nat);
    let v = eval_affine(x.m, x.args, x.pt, f.of().den())->Some_0;
    let (a, b) = (x.pt[d], y.pt[d]);
    match f {
        FoundData::Quotient { per, .. } => {
            lemma_closed_count(per as int, v, a);
            lemma_closed_count(per as int, v, b);
        },
        FoundData::Owner { list, up, .. } => {
            if a < b {
                lemma_one_owner(list, up, x.m, x.args, v, a, b);
            } else if b < a {
                lemma_one_owner(list, up, x.m, x.args, v, b, a);
            }
        },
    }
}

/// What `f` says of coordinate `d` hangs on the coordinates up to `d` alone.
pub proof fn lemma_says_kept(f: FoundData, d: int, x: At, y: At)
    requires
        f.reads_below(d) && f.says(d, x),
        0 <= d < x.pt.len() && d < y.pt.len(),
        x.m == y.m && x.args == y.args,
        forall|k: int| 0 <= k <= d ==> x.pt[k] == #[trigger] y.pt[k],
    ensures
        f.says(d, y),
{
    reveal(FoundData::says);
    reveal(FoundData::reads_below);
    lemma_affine_prefix(x.m, x.args, x.pt, y.pt, f.of().den(), d as nat);
}

/// **There is one**: a value of coordinate `d` at which it is what `f` says.
pub proof fn lemma_found_there(f: FoundData, d: int, x: At) -> (q: int)
    requires
        f.reads_below(d),
        0 <= d < x.pt.len(),
        f.grows(x.m, x.args) && f.reaches(x),
    ensures
        f.says(d, At { pt: x.pt.update(d, q), ..x }),
{
    reveal(FoundData::says);
    reveal(FoundData::reads_below);
    reveal(FoundData::reaches);
    let v = eval_affine(x.m, x.args, x.pt, f.of().den())->Some_0;
    let q = match f {
        FoundData::Quotient { per, .. } => {
            lemma_fundamental_div_mod(v, per as int);
            lemma_mod_bound(v, per as int);
            v / (per as int)
        },
        FoundData::Owner { list, up, .. } => {
            let n = owners(up, x.args)->Some_0;
            lemma_owner_there(list, up, x.m, x.args, v, n)
        },
    };
    let y = x.pt.update(d, q);
    assert forall|k: int| 0 <= k < d implies y[k] == #[trigger] x.pt[k] by {}
    lemma_affine_prefix(x.m, x.args, y, x.pt, f.of().den(), d as nat);
    q
}

} // verus!
