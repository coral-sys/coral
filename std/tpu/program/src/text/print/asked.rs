//! **Whether a list is well made** (`is_well_made`): asked of each value once, before anything is
//! written.
use super::*;

verus! {

/// Behind the line at `v` stand its further results.
fn stand_parts(t: &ProgramText, v: usize, many: usize) -> (r: bool)
    requires
        v + many <= t.values@.len(),
        many == results(t.values@[v as int].line),
    ensures
        r ==> has_parts(*t, v as int),
{
    let ghost n = t.values.len();
    let mut k = 1usize;
    while k < many
        invariant
            1 <= k,
            v + many <= n == t.values@.len(),
            forall|i: int|
                1 <= i < k && i < many ==> (#[trigger] t.values@[v + i]).line == (Line::Part {
                    of: v,
                    which: i as usize,
                }),
        decreases many - k,
    {
        match &t.values[v + k].line {
            Line::Part { of, which } => if *of != v || *which != k {
                return false;
            },
            _ => return false,
        }
        k += 1;
    }
    true
}

/// Whether both shapes are the same.
fn same_shape(x: &Vec<u64>, y: &Vec<u64>) -> (r: bool)
    ensures
        r ==> x@ == y@,
{
    if x.len() != y.len() {
        return false;
    }
    let mut i: usize = 0;
    while i < x.len()
        invariant
            i <= x@.len() == y@.len(),
            forall|k: int| 0 <= k < i ==> x@[k] == y@[k],
        decreases x@.len() - i,
    {
        if x[i] != y[i] {
            return false;
        }
        i += 1;
    }
    assert(x@ =~= y@);
    true
}

fn same_element(x: Element, y: Element) -> (r: bool)
    ensures
        r ==> x == y,
{
    x == y
}

/// Along `dim` the whole is as long as all chips' parts.
fn gathers_all(part: &Vec<u64>, all: &Vec<u64>, dim: u64, chips: u64) -> (r: bool)
    ensures
        r ==> dim < part@.len() && dim < all@.len() && all@[dim as int] == chips
            * part@[dim as int],
{
    if chips == 0 || dim >= part.len() as u64 || dim >= all.len() as u64 {
        return false;
    }
    let (own, whole) = (part[dim as usize], all[dim as usize]);
    proof {
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod(whole as int, chips as int);
    }
    whole % chips == 0 && whole / chips == own
}

/// The results that go into arguments' memory are there, each such an array, and no one twice.
fn into_stands(t: &ProgramText) -> (r: bool)
    requires
        t.into@.len() <= t.values@.len(),
        all_below(t.results@, t.values@.len() as int),
    ensures
        r ==> forall|n: int| 0 <= n < t.into@.len() ==> #[trigger] into_fits(*t, n),
        r ==> forall|n: int, m: int|
            0 <= n < m < t.into@.len() && #[trigger] t.into@[n] is Some ==> t.into@[n]
                != #[trigger] t.into@[m],
{
    let mut m: usize = 0;
    while m < t.into.len()
        invariant
            m <= t.into@.len() <= t.values@.len(),
            all_below(t.results@, t.values@.len() as int),
            forall|n: int| 0 <= n < m ==> #[trigger] into_fits(*t, n),
            forall|n: int, k: int|
                0 <= n < k < m && #[trigger] t.into@[n] is Some ==> t.into@[n]
                    != #[trigger] t.into@[k],
        decreases t.into@.len() - m,
    {
        if let Some(g) = t.into[m] {
            if g >= t.results.len() as u64 {
                return false;
            }
            let (own, of) = (&t.values[m], &t.values[t.results[g as usize]]);
            if !same_element(of.element, own.element) || !same_shape(&of.shape, &own.shape) {
                return false;
            }
            let mut n: usize = 0;
            while n < m
                invariant
                    n <= m < t.into@.len(),
                    t.into@[m as int] == Some(g),
                    forall|k: int| 0 <= k < n ==> #[trigger] t.into@[k] != Some(g),
                decreases m - n,
            {
                if let Some(other) = t.into[n] {
                    if other == g {
                        return false;
                    }
                }
                n += 1;
            }
        }
        m += 1;
    }
    true
}

fn places_stand(t: &ProgramText, x: usize, at: usize) -> (r: bool)
    ensures
        r ==> places_fit(*t, x, at) && 0 < shape_of(*t, at as int).len() && shape_of(
            *t,
            at as int,
        ).last() <= shape_of(*t, x as int).len(),
{
    if x >= t.values.len() || at >= t.values.len() {
        return false;
    }
    let (axes, places) = (t.values[x].shape.len(), &t.values[at].shape);
    places.len() > 0 && places[places.len() - 1] <= axes as u64 && places.len() < usize::MAX - axes
}

/// The lengths compared one by one are those of the new rows.
proof fn lemma_rows_stand(new: Seq<u64>, rows: u64, all: Seq<u64>, k: int)
    requires
        0 <= k <= all.len(),
        new.len() == 1 + all.len() - k && new[0] == rows,
        forall|i: int| k <= i < all.len() ==> new[1 + i - k] == #[trigger] all[i],
    ensures
        new == seq![rows] + all.skip(k),
{
    let want = seq![rows] + all.skip(k);
    assert forall|i: int| 0 <= i < new.len() implies #[trigger] new[i] == want[i] by {
        if i > 0 {
            assert(all[i - 1 + k] == new[i]);
        }
    }
    assert(new =~= want);
}

/// What is put has a row for each row of `places`, as long as the rest of `all`.
fn rows_stand(new: &Vec<u64>, places: &Vec<u64>, all: &Vec<u64>) -> (r: bool)
    ensures
        r ==> places@.len() == 2 && places@[1] <= all@.len() && new@ == seq![places@[0]]
            + all@.skip(places@[1] as int),
{
    if places.len() != 2 || places[1] > all.len() as u64 {
        return false;
    }
    let k = places[1] as usize;
    if new.len() == 0 || new[0] != places[0] || new.len() - 1 != all.len() - k {
        return false;
    }
    let mut d: usize = k;
    while d < all.len()
        invariant
            k <= d <= all@.len(),
            new@.len() == 1 + all@.len() - k,
            forall|i: int| k <= i < d ==> new@[1 + i - k] == #[trigger] all@[i],
        decreases all@.len() - d,
    {
        if new[1 + (d - k)] != all[d] {
            return false;
        }
        d += 1;
    }
    proof {
        lemma_rows_stand(new@, places@[0], all@, k as int);
    }
    true
}

fn starts_stand(starts: &Vec<u64>, shape: &Vec<u64>) -> (r: bool)
    ensures
        r ==> starts_fit(starts@, shape@),
{
    if starts.len() != shape.len() {
        return false;
    }
    let mut d: usize = 0;
    while d < starts.len()
        invariant
            d <= starts@.len() == shape@.len(),
            forall|i: int| 0 <= i < d ==> #[trigger] starts@[i] + shape@[i] <= u64::MAX,
        decreases starts@.len() - d,
    {
        if starts[d] > u64::MAX - shape[d] {
            return false;
        }
        d += 1;
    }
    true
}

fn stand_below(all: &Vec<usize>, n: usize) -> (r: bool)
    ensures
        r ==> all_below(all@, n as int),
{
    let mut i: usize = 0;
    while i < all.len()
        invariant
            i <= all@.len(),
            forall|k: int| 0 <= k < i ==> (#[trigger] all@[k]) < n,
        decreases all@.len() - i,
    {
        if all[i] >= n {
            return false;
        }
        i += 1;
    }
    true
}

fn stands(t: &ProgramText, v: usize) -> (r: bool)
    requires
        v < t.values@.len(),
    ensures
        r ==> value_fits(*t, v as int) && can_be_written(*t, v as int),
{
    let (all, it) = (t.values.len(), &t.values[v]);
    let (xs, many) = (reads(&it.line), results_of(&it.line));
    if matches!(it.line, Line::Argument(_)) != (v < t.into.len()) || !stand_below(&xs, v) || many
        == 0 || many > all - v {
        return false;
    }
    assert(all_below(operands(it.line), v as int));
    match &it.line {
        Line::Argument(n) => *n == v,
        Line::Part { of, which } => {
            if *of >= v || v - *of != *which {
                return false;
            }
            let line = &t.values[*of].line;
            matches!(line, Line::Sort { .. } | Line::Call { .. }) && *which < results_of(line)
        },
        Line::Constant(n) => is_constant_of(*n, it.element),
        Line::Slice { starts, .. } => starts_stand(starts, &it.shape),
        Line::AllReduce(x) => *x < all,
        Line::Dot { x, y, .. } => {
            if *x >= all || *y >= all {
                return false;
            }
            let (e, other) = (t.values[*x].element, t.values[*y].element);
            has_floats(e) && same_element(other, e) && (same_element(it.element, e) || same_element(
                it.element,
                Element::F32,
            ))
        },
        Line::AllGather { x, dim } => *x < all && gathers_all(
            &t.values[*x].shape,
            &it.shape,
            *dim,
            t.chips,
        ),
        Line::TakeRows { x, at } => places_stand(t, *x, *at),
        Line::PutRows { x, at, new, .. } => *new < all && places_stand(t, *x, *at) && same_element(
            t.values[*new].element,
            t.values[*x].element,
        ) && rows_stand(&t.values[*new].shape, &t.values[*at].shape, &t.values[*x].shape),
        Line::TakeAlong { x, at } => *x < all && *at < all && 0 < t.values[*x].shape.len()
            && t.values[*x].shape.len() < usize::MAX && t.values[*x].shape.len()
            == t.values[*at].shape.len(),
        Line::Select(x, _, _) | Line::BitcastConvert(x) => *x < all && same_shape(
            &t.values[*x].shape,
            &it.shape,
        ),
        Line::Reduce { x, by, .. } => *x < all && start_of(*by, t.values[*x].element).is_some(),
        Line::Sort { xs } => stand_below(xs, all) && 0 < t.values[xs[0]].shape.len() && stand_parts(
            t,
            v,
            many,
        ),
        Line::Call { kernel, .. } => *kernel < t.kernels.len() && stand_parts(t, v, many),
        _ => true,
    }
}

/// Whether the list is well made; if not, the value at which it is not.
pub(super) fn is_well_made(t: &ProgramText) -> (r: Result<(), usize>)
    ensures
        r is Ok ==> well_made(*t) && all_can_be_written(*t),
{
    if t.chips == 0 || t.into.len() > t.values.len() || !stand_below(&t.results, t.values.len())
        || !into_stands(t) {
        return Err(t.values.len());
    }
    let mut v: usize = 0;
    while v < t.values.len()
        invariant
            v <= t.values@.len(),
            forall|u: int| 0 <= u < v ==> #[trigger] value_fits(*t, u),
            forall|u: int| 0 <= u < v ==> #[trigger] can_be_written(*t, u),
        decreases t.values@.len() - v,
    {
        if !stands(t, v) {
            return Err(v);
        }
        v += 1;
    }
    Ok(())
}

} // verus!
