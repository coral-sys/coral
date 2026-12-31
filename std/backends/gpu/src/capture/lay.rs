//! **The lanes of a capture's ops** ([`laid`]): which of a graph's ops run beside the others, on
//! the GPU's second stream.
//!
//! An op goes to lane 1 where it can start earlier there than behind what lane 0 has so far. How
//! long an op takes is not known here, so a kernel counts as one length and a library call as four,
//! and a wait for the other lane as a quarter: the lengths move time alone. An op waits for every
//! earlier op that it has to come behind (`needs`), by its own lane or by one wait for the other.
//!
//! A library call stays on lane 0, always: a library runs on stream 0, and all sums over the GPUs
//! then stand in one line on each GPU.
//!
//! **Nothing runs beside a sum over the GPUs**: a sum comes behind every op before it, and every op
//! after it comes behind the sum. No program has asked a kernel beside one, for that needs all the
//! GPUs. It costs some hundredth of a millisecond a step (reckoned for DeepSeek-V4).
//!
//! Nothing is proved here of `needs`, nor of these two rules: whoever asks for the capture holds
//! the order that comes back against its needs, and the capture asks the order for the two rules
//! before it records anything (`apart`).
use coral_collections::ragged::RaggedRef;
use coral_runtime_plugin::device_order::{LaneCall, LaneOrder};
use vstd::prelude::*;

verus! {

/// What a kernel's call takes, in quarters.
const KERNEL: usize = 4;

/// What a library's call takes.
const LIBRARY: usize = 16;

/// What a wait for the other lane costs.
const CROSSING: usize = 1;

/// An op of a capture: how many calls it has, and what they are.
pub struct OpSize {
    /// How many calls.
    pub calls: usize,
    /// It is a library's: a product, or a sum over the GPUs.
    pub library: bool,
    /// It is a sum over the GPUs, or another collective.
    pub sum: bool,
}

/// One lane as far as it is laid.
struct Lane {
    /// When its last op ends.
    free: usize,
    /// Its last op, by its number.
    last: Option<usize>,
}

/// The larger one.
fn later(a: usize, b: usize) -> usize {
    if a < b {
        b
    } else {
        a
    }
}

/// When an op on `lane` can start that could start at `s.0` and now comes behind op `p` too, and
/// the last op of the other lane that it comes behind.
fn behind(
    s: (usize, Option<usize>),
    p: usize,
    lane: usize,
    order: &LaneOrder,
    ends: &[usize],
) -> (r: (usize, Option<usize>))
    requires
        order.wf() && order.view().len() == ends@.len(),
        s.1 matches Some(w) ==> w < ends@.len(),
    ensures
        r.1 matches Some(w) ==> w < ends@.len(),
{
    if p >= ends.len() {
        return s;
    }
    if order.calls()[p].lane == lane {
        return (later(s.0, ends[p]), s.1);
    }
    let far = match s.1 {
        Some(w) if w > p => w,
        _ => p,
    };
    (later(s.0, ends[p].saturating_add(CROSSING)), Some(far))
}

/// When the next op could start on `lane`, and the last op of the other lane that it has to come
/// behind: `needs`, and `also`.
fn start_on(
    lane: usize,
    free: usize,
    needs: &[usize],
    also: Option<usize>,
    order: &LaneOrder,
    ends: &[usize],
) -> (r: (usize, Option<usize>))
    requires
        order.wf() && order.view().len() == ends@.len(),
    ensures
        r.1 matches Some(w) ==> w < ends@.len(),
{
    let mut s: (usize, Option<usize>) = (free, None);
    if let Some(p) = also {
        s = behind(s, p, lane, order, ends);
    }
    let mut k: usize = 0;
    while k < needs.len()
        invariant
            k <= needs@.len() && order.wf() && order.view().len() == ends@.len(),
            s.1 matches Some(w) ==> w < ends@.len(),
        decreases needs@.len() - k,
    {
        s = behind(s, needs[k], lane, order, ends);
        k += 1;
    }
    s
}

/// **The order of `sizes.len()` ops** on at most `lanes` lanes, op `j` behind the ops that row `j`
/// of `needs` names. On one lane, or where a row is missing, each op comes behind the one before.
pub fn laid(needs: RaggedRef<'_, usize>, sizes: &[OpSize], lanes: usize) -> (r: LaneOrder)
    ensures
        r.wf() && r.view().len() == sizes@.len(),
{
    if lanes < 2 || needs.rows() != sizes.len() {
        return LaneOrder::one_lane(sizes.len());
    }
    let mut order = LaneOrder::new(2);
    let mut ends: Vec<usize> = Vec::new();
    let mut first = Lane { free: 0, last: None };
    let mut second = Lane { free: 0, last: None };
    // The last sum so far.
    let mut sum: Option<usize> = None;
    let mut j: usize = 0;
    while j < sizes.len()
        invariant
            j <= sizes@.len() && needs@.len() == sizes@.len(),
            order.wf() && order.lanes() == 2 && order.view().len() == j && ends@.len() == j,
            first.last matches Some(k) ==> k < j,
            second.last matches Some(k) ==> k < j,
        decreases sizes@.len() - j,
    {
        let row = needs.row(j);
        // A sum comes behind all of lane 1, and what comes later behind the last sum.
        let also = if sizes[j].sum {
            second.last
        } else {
            sum
        };
        let (at0, far0) = start_on(0, first.free, row, also, &order, ends.as_slice());
        let (at1, far1) = start_on(1, second.free, row, also, &order, ends.as_slice());
        let beside = j > 0 && !sizes[j].library && !sizes[j].sum && at1 < at0;
        let (at, far, last) = if beside {
            (at1, far1, second.last)
        } else {
            (at0, far0, first.last)
        };
        let mut after: Vec<usize> = Vec::new();
        if let Some(w) = far {
            // What the lane's last op is behind already needs no wait of its own.
            let known = match last {
                Some(l) => order.is_before(w, l),
                None => false,
            };
            if !known {
                after.push(w);
            }
        }
        let e = LaneCall {
            lane: if beside {
                1
            } else {
                0
            },
            after,
        };
        proof {
            reveal(LaneCall::fits);
        }
        let clock = order.clock_for(&e);
        order.add(e, clock);
        let one = if sizes[j].library {
            LIBRARY
        } else {
            KERNEL
        };
        let end = at.saturating_add(one.saturating_mul(sizes[j].calls));
        ends.push(end);
        if beside {
            second = Lane { free: end, last: Some(j) };
        } else {
            first = Lane { free: end, last: Some(j) };
        }
        if sizes[j].sum {
            sum = Some(j);
        }
        j += 1;
    }
    order
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use coral_collections::ragged::Ragged;

    /// Ops of one kernel call, those of `library` a library's.
    fn sizes(n: usize, library: &[usize]) -> Vec<OpSize> {
        (0..n)
            .map(|j| OpSize {
                calls: 1,
                library: library.contains(&j),
                sum: false,
            })
            .collect()
    }

    fn needs(rows: &[&[usize]]) -> Ragged<usize> {
        Ragged::from_rows(rows)
    }

    /// The first need that `o` does not keep.
    fn lost(o: &LaneOrder, needs: &Ragged<usize>) -> Option<(usize, usize)> {
        let all = needs.as_ref();
        (0..all.rows())
            .flat_map(|j| all.row(j).iter().map(move |i| (*i, j)))
            .find(|(i, j)| !o.is_before(*i, *j))
    }

    /// Two chains that meet at the end run beside each other, with one wait where they meet.
    #[test]
    fn two_chains_run_side_by_side_and_meet() {
        let all = needs(&[&[], &[], &[0], &[1], &[2, 3]]);
        let o = laid(all.as_ref(), &sizes(5, &[]), 2);
        let lanes: Vec<_> = o.calls().iter().map(|c| c.lane).collect();
        assert_eq!(lanes, [0, 1, 0, 1, 0]);
        let waits: Vec<_> = o.calls().iter().map(|c| c.after.clone()).collect();
        assert_eq!(waits, [vec![], vec![], vec![], vec![], vec![3]]);
        assert_eq!(lost(&o, &all), None);
        assert!(!o.is_before(0, 1) && !o.is_before(2, 3));
    }

    /// Where each op comes behind all before it, all stand on one lane; so they do on a card that
    /// records one.
    #[test]
    fn a_chain_stays_on_one_lane() {
        let all = needs(&[&[], &[0], &[0, 1], &[0, 1, 2]]);
        let free = needs(&[&[], &[], &[], &[]]);
        for (n, lanes) in [(&all, 2), (&free, 1)] {
            let o = laid(n.as_ref(), &sizes(4, &[]), lanes);
            assert!(o.calls().iter().all(|c| c.lane == 0 && c.after.is_empty()));
        }
    }

    /// **A library call never leaves lane 0**, though nothing holds it back: two sums that two
    /// cards begin in different orders wait for ever.
    #[test]
    fn a_library_call_stays_on_lane_0() {
        let free = needs(&[&[] as &[usize]; 6]);
        let o = laid(free.as_ref(), &sizes(6, &[1, 2, 4]), 2);
        assert!([1, 2, 4].iter().all(|j| o.calls()[*j].lane == 0));
        assert!(o.is_before(1, 2) && o.is_before(2, 4));
        assert!(o.calls().iter().any(|c| c.lane == 1), "the others may");
    }

    /// **Nothing runs beside a sum**: what comes before it ends before it starts, on both lanes,
    /// and what comes later starts behind it.
    #[test]
    fn nothing_runs_beside_a_sum() {
        let free = needs(&[&[] as &[usize]; 12]);
        let all = |sums: &[usize]| {
            let mut s = sizes(12, sums);
            sums.iter().for_each(|j| s[*j].sum = true);
            laid(free.as_ref(), &s, 2)
        };
        let o = all(&[5, 6]);
        assert!(o.calls().iter().filter(|c| c.lane == 1).count() > 2);
        for s in [5, 6] {
            assert!((0..s).all(|i| o.is_before(i, s)) && (s + 1..12).all(|i| o.is_before(s, i)));
        }
        // Without the word some op does run beside it.
        let o = laid(free.as_ref(), &sizes(12, &[5, 6]), 2);
        assert!((0..5).any(|i| !o.is_before(i, 5)));
    }

    /// **No need is lost**, over 400 made-up lists of needs, and the second lane is used.
    #[test]
    fn every_need_is_kept() {
        let (mut x, mut beside) = (12_345u64, 0);
        let mut next = |below: usize| {
            x = x
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (x >> 33) as usize % below
        };
        for _ in 0..400 {
            let n = 2 + next(40);
            let rows: Vec<Vec<usize>> = (0..n)
                .map(|j| (0..j).filter(|_| next(6) == 0).collect())
                .collect();
            let all = needs(&rows.iter().map(Vec::as_slice).collect::<Vec<_>>());
            let library: Vec<_> = (0..n).filter(|_| next(8) == 0).collect();
            let o = laid(all.as_ref(), &sizes(n, &library), 2);
            assert_eq!(lost(&o, &all), None, "{rows:?}");
            beside += o.calls().iter().filter(|c| c.lane == 1).count();
        }
        assert!(beside > 1_000, "{beside}");
    }
}
