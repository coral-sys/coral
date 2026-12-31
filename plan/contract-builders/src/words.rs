//! **Words of a launch's lists**: `stated` for a constant of a build, [`fields`] for a struct that
//! a kernel takes by value, [`with`] for a list that goes on with another, and [`mindiv`], the
//! waves of vLLM's small products.
use crate::boxes::ViewOf;
use crate::buffer::{Buf, NumFormat};
use crate::contract::{IntoGiven, NamedSlot, SlotArg, SlotGiven};
use crate::num::*;
use crate::said::*;
use crate::table::{MapElem, StatedWord};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{Args, Mem, Point};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::div_mod::{lemma_div_decreases, lemma_small_mod};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{
    lemma_mul_inequality, lemma_mul_is_commutative, lemma_mul_strictly_positive,
};
use vstd::prelude::*;
use vstd::string::*;

verus! {

/// What a contract may say of a constant of its build.
pub trait IntoStated: Sized {
    /// `r` says it of the constant `name`.
    spec fn states(self, name: &'static str, r: StatedWord) -> bool;

    /// It as what is said of the constant `name`.
    fn stated(self, name: &'static str) -> (r: StatedWord)
        ensures
            self.states(name, r),
    ;
}

impl IntoStated for usize {
    // verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
    open spec fn states(self, name: &'static str, r: StatedWord) -> bool {
        (r == StatedWord::Number(name, self))
    }

    fn stated(self, name: &'static str) -> StatedWord {
        StatedWord::Number(name, self)
    }
}

impl IntoStated for i32 {
    // verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
    open spec fn states(self, name: &'static str, r: StatedWord) -> bool {
        (r == if self >= 0 {
            StatedWord::Number(name, self as usize)
        } else {
            StatedWord::Refused(name)
        })
    }

    fn stated(self, name: &'static str) -> StatedWord {
        if self >= 0 {
            StatedWord::Number(name, self as usize)
        } else {
            StatedWord::Refused(name)
        }
    }
}

impl IntoStated for Num {
    // verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
    open spec fn states(self, name: &'static str, r: StatedWord) -> bool {
        (r matches StatedWord::Number(own, n) ==> own == name && always(self, n as int)) && (!(
        r is Text))
    }

    fn stated(self, name: &'static str) -> StatedWord {
        proof {
            reveal(always::<usize>);
        }
        match self.size() {
            Some(n) => if self.why().is_none() {
                StatedWord::Number(name, n)
            } else {
                StatedWord::Refused(name)
            },
            None => StatedWord::Refused(name),
        }
    }
}

/// The word of a manifest, as it is spelled there: `"silu"`, `"-1"`, `"1e-06"`.
impl IntoStated for &'static str {
    // verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
    open spec fn states(self, name: &'static str, r: StatedWord) -> bool {
        (r == StatedWord::Text(name, self))
    }

    fn stated(self, name: &'static str) -> StatedWord {
        StatedWord::Text(name, self)
    }
}

/// The build was compiled with `x` under `name`.
pub fn stated<X: IntoStated>(name: &'static str, x: X) -> (r: StatedWord)
    ensures
        x.states(name, r),
{
    x.stated(name)
}

/// The list `a`, and `b` behind it.
pub fn with<T>(a: Vec<T>, b: Vec<T>) -> (r: Vec<T>)
    ensures
        r@ == a@ + b@,
{
    let (mut a, mut b) = (a, b);
    a.append(&mut b);
    a
}

/// The name of the field `field` of the struct `of`, as the table of builds has it: `params.rank`.
fn field_name(of: &str, field: &str) -> (r: String)
    ensures
        r@ == of@ + "."@ + field@,
{
    let mut r = String::from_str(of);
    r.append(".");
    r.append(field);
    r
}

/// If `format` is tf32, what a tensor map makes of f32, then `x` holds f32.
// verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
pub open spec fn tf32_is_of_f32(x: Buf, format: NumFormat) -> bool {
    format.elem == Some(MapElem::Tf32) ==> x.format.elem == Some(MapElem::F32)
}

/// `b` is the pointer `a`, said as one to elements of `format`, which `a` did not have, with the
/// same views.
// verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
pub open spec fn is_as(a: SlotGiven, format: NumFormat, b: SlotGiven) -> bool {
    &&& b.views(false) == a.views(false)
    &&& b.views(true) == a.views(true)
    &&& match a.arg() {
        SlotArg::Pointer(x, n) => x.format.codec != format.codec && tf32_is_of_f32(x, format)
            && b.arg() == SlotArg::As(Buf { format, ..x }, n),
        _ => false,
    }
}

/// `x as F`: the pointer `x`, given to a parameter that takes one to elements of `format`; what the
/// launch reads and writes there stays as `x` says it.
pub fn shown_as<X: IntoGiven>(x: X, format: NumFormat) -> (r: SlotGiven)
    ensures
        r.fine() ==> exists|g: SlotGiven| #[trigger] x.gives(g) && is_as(g, format, r),
{
    let g = x.given();
    let ghost given = g;
    let SlotGiven { arg, reads, writes } = g;
    let arg = match arg {
        SlotArg::Pointer(x, n) => if x.format.codec == format.codec {
            SlotArg::Number(refused("`as` the buffer's own format says nothing"))
        } else if matches!(format.elem, Some(MapElem::Tf32))
            && !matches!(
            x.format.elem,
            Some(MapElem::F32)
        ) {
            SlotArg::Number(
                refused("tf32 is what a tensor map makes of f32, and of no other format"),
            )
        } else {
            SlotArg::As(Buf { format, ..x }, n)
        },
        _ => SlotArg::Number(refused("`as` stands behind a pointer")),
    };
    let r = SlotGiven { arg, reads, writes };
    assert(x.gives(given));
    r
}

/// The fields of a struct that a kernel takes by value, each by its name; a field may be a struct
/// itself. What the launch reads and writes by one stands beside the whole.
pub fn fields(all: Vec<NamedSlot>) -> (r: SlotGiven)
    ensures
        r.arg() matches SlotArg::Fields(f) && words_den(f@) == words_given(all@),
        r.views(false) == views_beside(all@, false) && r.views(true) == views_beside(all@, true),
        r.views_fine() ==> forall|j: int|
            0 <= j < all@.len() ==> (#[trigger] all@[j]).given().views_fine(),
{
    proof {
        reveal(all_fine);
    }
    let ghost given = all@;
    let mut out: Vec<(String, SlotArg)> = Vec::new();
    let mut reads: Vec<ViewOf> = Vec::new();
    let mut writes: Vec<ViewOf> = Vec::new();
    proof {
        assert(words_den(out@) =~= words_given(given.take(0)));
        assert(cores(reads@, false) =~= views_beside(given.take(0), false));
        assert(cores(writes@, true) =~= views_beside(given.take(0), true));
    }
    for s in it: all
        invariant
            it.seq() == given,
            words_den(out@) == words_given(given.take(it.index@)),
            cores(reads@, false) == views_beside(given.take(it.index@), false),
            cores(writes@, true) == views_beside(given.take(it.index@), true),
            all_fine(reads@) && all_fine(writes@) ==> forall|j: int|
                0 <= j < it.index@ ==> (#[trigger] given[j]).given().views_fine(),
    {
        proof {
            reveal(all_fine);
        }
        let ghost (i, read, stored) = (it.index@, reads@, writes@);
        proof {
            assert(given.take(i + 1).drop_last() =~= given.take(i));
            assert(given.take(i + 1).last() == given[i]);
        }
        let NamedSlot { name, given: one } = s;
        let SlotGiven { arg, reads: mut r, writes: mut w } = one;
        let ghost (more, less) = (r@, w@);
        reads.append(&mut r);
        writes.append(&mut w);
        put(&mut out, name, arg);
        proof {
            assert(cores(reads@, false) =~= cores(read, false) + cores(more, false));
            assert(cores(writes@, true) =~= cores(stored, true) + cores(less, true));
            if all_fine(reads@) && all_fine(writes@) {
                assert forall|k: int| 0 <= k < read.len() implies (#[trigger] read[k]).ok() by {
                    assert(reads@[k] == read[k]);
                }
                assert forall|k: int| 0 <= k < more.len() implies (#[trigger] more[k]).ok() by {
                    assert(reads@[read.len() + k] == more[k]);
                }
                assert forall|k: int| 0 <= k < stored.len() implies (#[trigger] stored[k]).ok() by {
                    assert(writes@[k] == stored[k]);
                }
                assert forall|k: int| 0 <= k < less.len() implies (#[trigger] less[k]).ok() by {
                    assert(writes@[stored.len() + k] == less[k]);
                }
            }
        }
    }
    assert(given.take(given.len() as int) =~= given);
    SlotGiven { arg: SlotArg::Fields(out), reads, writes }
}

/// `out`, with the argument `arg` for the parameter `name` behind it, or, where `arg` is a struct,
/// one for each of its fields.
fn put(out: &mut Vec<(String, SlotArg)>, name: String, arg: SlotArg)
    ensures
        words_den(final(out)@) == words_den(old(out)@) + words_of(name@, arg),
{
    let ghost before = words_den(out@);
    match arg {
        SlotArg::Fields(inner) => {
            let ghost all = inner@;
            let ghost said = words_of(name@, arg);
            for f in it: inner
                invariant
                    it.seq() == all,
                    said == all.map_values(|f: (String, SlotArg)| (name@ + "."@ + f.0@, f.1)),
                    words_den(out@) == before + said.take(it.index@),
            {
                let ghost now = out@;
                let ghost i = it.index@;
                let (field, arg) = f;
                out.push((field_name(name.as_str(), field.as_str()), arg));
                assert(words_den(out@) =~= words_den(now).push(said[i]));
                assert(words_den(out@) =~= before + said.take(i + 1));
            }
            assert(said.take(said.len() as int) =~= said);
        },
        arg => {
            let ghost now = out@;
            out.push((name, arg));
            assert(words_den(out@) =~= words_den(now) + seq![(name@, arg)]);
        },
    }
}

/// What `slots` gives to each parameter of a build, by its name: a field of a struct is a parameter
/// of its own.
pub(crate) fn by_parameter(slots: Vec<NamedSlot>) -> (r: Vec<(String, SlotArg)>)
    ensures
        words_den(r@) == words_given(slots@),
{
    let ghost all = slots@;
    let mut out: Vec<(String, SlotArg)> = Vec::new();
    assert(words_den(out@) =~= words_given(all.take(0)));
    for s in it: slots
        invariant
            it.seq() == all,
            words_den(out@) == words_given(all.take(it.index@)),
    {
        proof {
            let i = it.index@;
            assert(all.take(i + 1).drop_last() =~= all.take(i));
            assert(all.take(i + 1).last() == all[i]);
        }
        put(&mut out, s.name, s.given.arg);
    }
    assert(all.take(all.len() as int) =~= all);
    out
}

/// `a / b` rounded up.
closed spec fn passes_of(a: int, b: int) -> int {
    a / b + if a % b == 0 {
        0int
    } else {
        1
    }
}

/// `w` waves, of `most` at the most, need as many passes over `outputs` as `most` do, `each` a
/// wave, and no fewer that the kernel's maker tries do: of over 12 those from `most - 12` on.
pub closed spec fn is_mindiv(outputs: int, each: int, most: int, w: int) -> bool {
    let from = if most > 12 {
        most - 12
    } else {
        1
    };
    &&& 0 < each && from <= w <= most
    &&& passes_of(outputs, each * w) == passes_of(outputs, each * most)
    &&& forall|v: int|
        from <= v < w ==> #[trigger] passes_of(outputs, each * v) != passes_of(outputs, each * most)
}

/// `a / b` rounded up, for a `b` over 0.
fn passes(a: usize, b: usize) -> (r: usize)
    requires
        b > 0,
    ensures
        r == passes_of(a as int, b as int),
{
    if a % b == 0 {
        a / b
    } else {
        proof {
            if b == 1 {
                assert(a % 1 == 0);
            }
            if a == 0 {
                lemma_small_mod(0, b as nat);
            }
            lemma_div_decreases(a as int, b as int);
        }
        a / b + 1
    }
}

/// The fewest of at most `most` waves that need as many passes over `outputs` as `most` do, `each`
/// a wave: vLLM's rule for its small products. Of 16 waves it tries 4 and more.
pub fn mindiv<A: IntoNum, B: IntoNum, C: IntoNum>(outputs: A, each: B, most: C) -> (r: Num)
    ensures
        r.ok() ==> exists|o: int, e: int, m: int, w: int| #[trigger]
            is_mindiv(o, e, m, w) && always(outputs, o) && always(each, e) && always(most, m)
                && always(r, w),
{
    let (a, b, c) = (outputs.num(), each.num(), most.num());
    let ghost asked = (outputs, each, most);
    if let Some(why) = first(a.why(), first(b.why(), c.why())) {
        return refused(why);
    }
    let (Some(outputs), Some(each), Some(most)) = (a.size(), b.size(), c.size()) else {
        return refused("the waves of a group are reckoned from constants");
    };
    if each == 0 || most == 0 {
        return refused("a size of the contract is divided by 0");
    }
    let Some(whole) = each.checked_mul(most) else {
        return refused("a size of the contract does not fit 64 bits");
    };
    proof {
        lemma_mul_strictly_positive(each as int, most as int);
    }
    let least = passes(outputs, whole);
    let from: usize = if most > 12 {
        most - 12
    } else {
        1
    };
    let mut w: usize = from;
    while w < most
        invariant
            1 <= from <= w <= most,
            each > 0,
            whole == each * most,
            least == passes_of(outputs as int, each * most),
            forall|v: int|
                from <= v < w ==> #[trigger] passes_of(outputs as int, each * v) != least,
        ensures
            passes_of(outputs as int, each * w) == least,
            1 <= from <= w <= most,
            forall|v: int|
                from <= v < w ==> #[trigger] passes_of(outputs as int, each * v) != least,
        decreases most - w,
    {
        proof {
            lemma_mul_strictly_positive(each as int, w as int);
            lemma_mul_inequality(w as int, most as int, each as int);
            lemma_mul_is_commutative(w as int, each as int);
            lemma_mul_is_commutative(most as int, each as int);
        }
        if passes(outputs, each * w) == least {
            break;
        }
        w += 1;
    }
    let r = w.num();
    proof {
        reveal(always::<usize>);
        assert forall|m: Mem, args: Args, pt: Point| #[trigger]
            asked.0.val(m, args, pt) == Some(outputs as int) by {
            assert(a.says(m, args, pt) == asked.0.val(m, args, pt));
        }
        assert forall|m: Mem, args: Args, pt: Point| #[trigger]
            asked.1.val(m, args, pt) == Some(each as int) by {
            assert(b.says(m, args, pt) == asked.1.val(m, args, pt));
        }
        assert forall|m: Mem, args: Args, pt: Point| #[trigger]
            asked.2.val(m, args, pt) == Some(most as int) by {
            assert(c.says(m, args, pt) == asked.2.val(m, args, pt));
        }
        assert(is_mindiv(outputs as int, each as int, most as int, w as int));
        if r.ok() {
            assert forall|m: Mem, args: Args, pt: Point| #[trigger]
                r.val(m, args, pt) == Some(w as int) by {
                assert(r.says(m, args, pt) == w.val(m, args, pt));
            }
            assert(a.ok() && b.ok() && c.ok());
            assert(always(asked.0, outputs as int));
            assert(always(asked.1, each as int));
            assert(always(asked.2, most as int));
            assert(always(r, w as int));
        }
    }
    r
}

} // verus!
#[cfg(test)]
#[path = "words_tests.rs"]
mod tests;
