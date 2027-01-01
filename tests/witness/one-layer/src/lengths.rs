//! **Whether an operator's words fit the lengths of a contract's ports** (`Fits`), asked of
//! numbers. A yes says that the operator takes all inputs of those lengths, so that it has a result
//! on them.
use super::operators::*;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::attr_words;
use coral_graph_ir::plugin::op::OpSpec;
use coral_op_dense::activation::*;
use coral_op_dense::attention::*;
use coral_op_dense::attention_scaled::*;
use coral_op_dense::copy::*;
use coral_op_dense::gated::*;
use coral_op_dense::linear::*;
use coral_op_dense::lookup_rows::*;
use coral_op_dense::norm::*;
use coral_op_dense::norm_plus_one::*;
use coral_op_dense::places::product;
use coral_op_dense::rotate::*;
use coral_op_dense::sample::*;
use coral_op_dense::scale::*;
use coral_spec::model::eval::Tensor;
use vstd::prelude::*;
use vstd::slice::slice_subrange;

verus! {

/// What the plan says of a port's tensors.
pub struct PortSeen {
    /// The length of each member.
    pub len: u64,
    /// There is one member; else at least one, unless there are `few`.
    pub one: bool,
    /// There is one member or none, as at the port on the output of the step before: a step that
    /// the host feeds takes none there.
    pub few: bool,
    /// It has any number of members, none too, as at a port of kept pages before a request's first
    /// token. Only an operand that goes on may start from it.
    pub any: bool,
    /// A port with as many members, by the same count; the port itself if there is none.
    pub like: usize,
    /// Its format reads whole numbers alone.
    pub whole: bool,
    /// And none below 0.
    pub natural: bool,
}

/// So many members are what `y` says.
pub open spec fn members_right(y: PortSeen, n: nat) -> bool {
    &&& y.one ==> n == 1
    &&& if y.any {
        true
    } else if y.few {
        n <= 1
    } else {
        1 <= n
    }
}

/// The inputs are what is said of the ports.
pub open spec fn as_seen(ins: Seq<Seq<Tensor>>, ps: Seq<PortSeen>) -> bool {
    &&& ins.len() == ps.len()
    &&& forall|p: int|
        0 <= p < ps.len() ==> {
            let x = #[trigger] ins[p];
            &&& members_right(ps[p], x.len())
            &&& ps[p].like < ps.len() ==> x.len() == ins[ps[p].like as int].len()
            &&& forall|j: int| 0 <= j < x.len() ==> (#[trigger] x[j]).len() == ps[p].len
            &&& ps[p].whole ==> forall|j: int, e: int|
                0 <= j < x.len() && 0 <= e < x[j].len() ==> #[trigger] x[j][e]
                    == x[j][e].floor() as real
            &&& ps[p].natural ==> forall|j: int, e: int|
                0 <= j < x.len() && 0 <= e < x[j].len() ==> #[trigger] x[j][e] >= 0real
        }
}

/// Port `p` has one member of `len` numbers.
pub fn has_one(ps: &[PortSeen], p: usize, len: Option<u64>) -> (r: bool)
    requires
        p < ps@.len(),
    ensures
        r ==> ps@[p as int].one && len == Some(ps@[p as int].len),
{
    match len {
        Some(n) => ps[p].one && ps[p].len == n,
        None => false,
    }
}

/// An operator whose words can be held against the ports' lengths.
pub trait Fits: HasResult {
    /// It takes all inputs of these lengths.
    fn fits(w: &[u64], ps: &[PortSeen]) -> (r: bool)
        ensures
            r ==> Self::wf(attr_words(w@)) && forall|ins: Seq<Seq<Tensor>>| #[trigger]
                as_seen(ins, ps@) ==> Self::takes(attr_words(w@), ins),
    ;

    /// How long its result is.
    fn result_len(w: &[u64]) -> (n: Option<u64>)
        requires
            Self::wf(attr_words(w@)),
        ensures
            n matches Some(k) ==> k == Self::gives(attr_words(w@)),
    ;

    /// The input that an exact operator takes its numbers from.
    fn from_port() -> (p: usize)
        ensures
            p == Self::from(),
    ;
}

impl Fits for Matmul {
    fn fits(w: &[u64], ps: &[PortSeen]) -> (r: bool) {
        Self::check(w).is_some() && ps.len() == 2 && has_one(ps, 0, product(w[0], w[2])) && has_one(
            ps,
            1,
            product(w[1], w[2]),
        )
    }

    fn result_len(w: &[u64]) -> (n: Option<u64>) {
        product(w[0], w[1])
    }

    fn from_port() -> (p: usize) {
        0
    }
}

impl Fits for Add {
    fn fits(w: &[u64], ps: &[PortSeen]) -> (r: bool) {
        if Self::check(w).is_none() || ps.len() as u64 != w[1] {
            return false;
        }
        let mut k: usize = 0;
        while k < ps.len()
            invariant
                w@.len() == 3 && k <= ps@.len(),
                forall|i: int| 0 <= i < k ==> (#[trigger] ps@[i]).one && ps@[i].len == w@[0],
            decreases ps@.len() - k,
        {
            if !has_one(ps, k, Some(w[0])) {
                return false;
            }
            k += 1;
        }
        true
    }

    fn result_len(w: &[u64]) -> (n: Option<u64>) {
        Some(w[0])
    }

    fn from_port() -> (p: usize) {
        0
    }
}

impl Fits for GatedSilu {
    fn fits(w: &[u64], ps: &[PortSeen]) -> (r: bool) {
        Self::check(w).is_some() && ps.len() == 2 && has_one(ps, 0, Some(w[0])) && has_one(
            ps,
            1,
            Some(w[0]),
        )
    }

    fn result_len(w: &[u64]) -> (n: Option<u64>) {
        Some(w[0])
    }

    fn from_port() -> (p: usize) {
        0
    }
}

impl Fits for GatedGeluTanh {
    fn fits(w: &[u64], ps: &[PortSeen]) -> (r: bool) {
        Self::check(w).is_some() && GatedSilu::fits(w, ps)
    }

    fn result_len(w: &[u64]) -> (n: Option<u64>) {
        GatedSilu::result_len(w)
    }

    fn from_port() -> (p: usize) {
        0
    }
}

/// `a * (b * c)`, if it fits a word.
fn product3(a: u64, b: u64, c: u64) -> (r: Option<u64>)
    ensures
        r matches Some(k) ==> k == a * (b * c),
{
    match product(b, c) {
        Some(x) => product(a, x),
        None => None,
    }
}

impl Fits for Rotate {
    fn fits(w: &[u64], ps: &[PortSeen]) -> (r: bool) {
        Self::check(w).is_some() && ps.len() == 3 && has_one(ps, 0, product3(w[0], w[1], w[2]))
            && has_one(ps, 1, product(w[0], w[2])) && has_one(ps, 2, product(w[0], w[2]))
    }

    fn result_len(w: &[u64]) -> (n: Option<u64>) {
        product3(w[0], w[1], w[2])
    }

    fn from_port() -> (p: usize) {
        0
    }
}

impl Fits for RmsNorm {
    fn fits(w: &[u64], ps: &[PortSeen]) -> (r: bool) {
        Self::check(w).is_some() && ps.len() == 2 && has_one(ps, 0, product(w[0], w[1])) && has_one(
            ps,
            1,
            Some(w[1]),
        )
    }

    fn result_len(w: &[u64]) -> (n: Option<u64>) {
        product(w[0], w[1])
    }

    fn from_port() -> (p: usize) {
        0
    }
}

impl Fits for RmsNormPlusOne {
    fn fits(w: &[u64], ps: &[PortSeen]) -> (r: bool) {
        Self::check(w).is_some() && RmsNorm::fits(w, ps)
    }

    fn result_len(w: &[u64]) -> (n: Option<u64>) {
        RmsNorm::result_len(w)
    }

    fn from_port() -> (p: usize) {
        0
    }
}

impl Fits for Attend {
    fn fits(w: &[u64], ps: &[PortSeen]) -> (r: bool) {
        proof {
            reveal(attention_wf);
        }
        if Self::check(w).is_none() || w[6] != 0 || ps.len() != 3 {
            return false;
        }
        // The keys and the values have a member for each step that is read: as many of the one as
        // of the other.

        let Some(kv) = product3(w[0], w[2], w[3]) else {
            return false;
        };
        has_one(ps, 0, product3(w[0], w[1], w[3])) && ps[1].len == kv && ps[2].len == kv
            && ps[2].like == 1 && !ps[1].few && !ps[1].any
    }

    fn result_len(w: &[u64]) -> (n: Option<u64>) {
        proof {
            reveal(attention_wf);
        }
        product3(w[0], w[1], w[3])
    }

    fn from_port() -> (p: usize) {
        0
    }
}

/// The words of `Attend` in front of the divisor.
fn head_words(w: &[u64]) -> (r: &[u64])
    requires
        w@.len() == 9,
    ensures
        attr_words(r@) == attr_words(w@).subrange(0, 8),
{
    let r = slice_subrange(w, 0, 8);
    assert(attr_words(r@) =~= attr_words(w@).subrange(0, 8));
    r
}

impl Fits for AttendScaled {
    fn fits(w: &[u64], ps: &[PortSeen]) -> (r: bool) {
        Self::check(w).is_some() && w.len() == 9 && Attend::fits(head_words(w), ps)
    }

    fn result_len(w: &[u64]) -> (n: Option<u64>) {
        Attend::result_len(head_words(w))
    }

    fn from_port() -> (p: usize) {
        0
    }
}

impl Fits for Lookup {
    fn fits(w: &[u64], ps: &[PortSeen]) -> (r: bool) {
        Self::check(w).is_some() && ps.len() == 2 && ps[0].whole && has_one(ps, 0, Some(w[0]))
            && has_one(ps, 1, product(w[1], w[2]))
    }

    fn result_len(w: &[u64]) -> (n: Option<u64>) {
        product(w[0], w[2])
    }

    fn from_port() -> (p: usize) {
        1
    }
}

impl Fits for LookupRows {
    fn fits(w: &[u64], ps: &[PortSeen]) -> (r: bool) {
        Self::check(w).is_some() && ps.len() == 2 && ps[0].whole && has_one(ps, 0, Some(w[0]))
            && has_one(ps, 1, product(w[1], w[2]))
    }

    fn result_len(w: &[u64]) -> (n: Option<u64>) {
        product(w[0], w[2])
    }

    fn from_port() -> (p: usize) {
        1
    }
}

impl Fits for Scale {
    fn fits(w: &[u64], ps: &[PortSeen]) -> (r: bool) {
        Self::check(w).is_some() && ps.len() == 1 && has_one(ps, 0, Some(w[0]))
    }

    fn result_len(w: &[u64]) -> (n: Option<u64>) {
        Some(w[0])
    }

    fn from_port() -> (p: usize) {
        0
    }
}

impl Fits for RepeatSlice {
    fn fits(w: &[u64], ps: &[PortSeen]) -> (r: bool) {
        Self::check(w).is_some() && ps.len() == 1 && has_one(ps, 0, Some(w[0]))
    }

    fn result_len(w: &[u64]) -> (n: Option<u64>) {
        product(w[3], w[2])
    }

    fn from_port() -> (p: usize) {
        0
    }
}

impl Fits for Sample {
    fn fits(w: &[u64], ps: &[PortSeen]) -> (r: bool) {
        proof {
            lemma_sample_wf(attr_words(w@));
        }
        Self::check(w).is_some() && w.len() == 1 && w[0] >= 1 && w[0] <= MAX_VOCAB && ps.len() == 3
            && ps[1].whole && ps[1].natural && has_one(ps, 0, Some(w[0])) && has_one(
            ps,
            1,
            Some(SETTINGS_WORDS),
        ) && has_one(ps, 2, Some(1))
    }

    fn result_len(_w: &[u64]) -> (n: Option<u64>) {
        Some(1)
    }

    fn from_port() -> (p: usize) {
        0
    }
}

} // verus!
