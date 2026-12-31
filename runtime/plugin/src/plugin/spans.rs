//! **Ranges of addresses, kept as a few joined spans** ([`JoinedSpans`]). Every range lies in one
//! of the spans, so a new range that meets no span meets no range. Slots that a driver layer cuts
//! one after the other from a large block make about one span a block, however many they are, and a
//! new range is compared with the spans alone. The arena and a backend check the memory that they
//! give this way ([`HostGiven`](crate::plugin::arena::HostGiven)), and the session checks all its
//! homes once more.
//!
//! Each range has a number, its `row`, and only ranges with the same number are compared. A caller
//! whose device ids name one memory gives them all the same number.
use vstd::prelude::*;

verus! {

/// Range `r` meets no byte of `s`: each is a row, the first address and the one after the last.
// verus-lint: allow(no-new-open-spec): two comparisons; a caller with two ranges reads them
pub open spec fn clear_of(s: (u64, u64, u64), r: (u64, u64, u64)) -> bool {
    s.0 != r.0 || r.2 <= s.1 || s.2 <= r.1
}

/// Range `r` lies in span `s`.
spec fn in_span(s: (u64, u64, u64), r: (u64, u64, u64)) -> bool {
    s.0 == r.0 && s.1 <= r.1 && r.2 <= s.2
}

/// Range `r` lies in one of the spans.
spec fn held(spans: Seq<(u64, u64, u64)>, r: (u64, u64, u64)) -> bool {
    exists|k: int| 0 <= k < spans.len() && in_span(#[trigger] spans[k], r)
}

/// Every range lies in a span.
#[verifier::opaque]
spec fn spans_hold(spans: Seq<(u64, u64, u64)>, ranges: Seq<(u64, u64, u64)>) -> bool {
    forall|i: int| 0 <= i < ranges.len() ==> held(spans, #[trigger] ranges[i])
}

/// **The ranges so far, in their order.** What is kept of them at run time is the spans that hold
/// them.
pub struct JoinedSpans {
    /// Each span's row, its first address and the one after its last.
    spans: Vec<(u64, u64, u64)>,
    /// **The grain by which ranges are joined**: where two of them both begin at multiples of it,
    /// the bytes between the end of the first and the next multiple belong to nobody, and the span
    /// takes them in. No proof depends on it: with a wrong one a start is slow or a free range is
    /// refused, but no two ranges meet.
    grain: u64,
    #[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "a ghost field, which only proofs read"))]
    ranges: Ghost<Seq<(u64, u64, u64)>>,
}

impl JoinedSpans {
    /// The ranges: the row of each, its first address and the one after its last.
    pub closed spec fn ranges(&self) -> Seq<(u64, u64, u64)> {
        self.ranges@
    }

    /// The spans hold them all.
    pub closed spec fn wf(&self) -> bool {
        spans_hold(self.spans@, self.ranges@)
    }

    /// No range. `grain`: what the slots begin at multiples of, as the backend that cuts them says
    /// ([`DeviceMemory::slot_grain`](crate::plugin::backend::DeviceMemory::slot_grain)). With 0 or
    /// 1 only ranges that touch are joined.
    pub fn none(grain: u64) -> (s: JoinedSpans)
        ensures
            s.wf() && s.ranges() == Seq::<(u64, u64, u64)>::empty(),
    {
        proof {
            reveal(spans_hold);
        }
        JoinedSpans { spans: Vec::new(), grain, ranges: Ghost(Seq::empty()) }
    }

    /// **Whether the bytes of `row` from `base` up to, not including, `end` meet no span**, and so
    /// no range. `false` may also mean that they lie in bytes that a span took in and that were
    /// given to nobody.
    pub fn meets_none(&self, row: u64, base: u64, end: u64) -> (none: bool)
        requires
            self.wf(),
        ensures
            none ==> forall|i: int|
                0 <= i < self.ranges().len() ==> clear_of(
                    #[trigger] self.ranges()[i],
                    (row, base, end),
                ),
    {
        let mut k: usize = 0;
        while k < self.spans.len()
            invariant
                k <= self.spans@.len(),
                forall|j: int| 0 <= j < k ==> clear_of(#[trigger] self.spans@[j], (row, base, end)),
            decreases self.spans@.len() - k,
        {
            let s = self.spans[k];
            if !(end <= s.1 || s.2 <= base) && s.0 == row {
                return false;
            }
            assert(clear_of(self.spans@[k as int], (row, base, end)));
            k += 1;
        }
        proof {
            lemma_clear(self.spans@, self.ranges@, (row, base, end));
        }
        true
    }

    /// **Adds a range.** It goes into the span that ends where the range begins, or less than
    /// a grain before it if both begin at a multiple of that. The newest span is tried first,
    /// since a block is cut from its start to its end. Otherwise the range gets a span of its own.
    /// Bytes between two ranges that begin anywhere, as a heap gives them, stay free.
    #[allow(clippy::manual_is_multiple_of, reason = "Verus has no specification for is_multiple_of")]
    pub fn join(&mut self, row: u64, base: u64, end: u64)
        requires
            old(self).wf(),
        ensures
            final(self).wf() && final(self).ranges() == old(self).ranges().push((row, base, end)),
    {
        let ghost (was, ranges) = (self.spans@, self.ranges@);
        self.ranges = Ghost(ranges.push((row, base, end)));
        let mut k: usize = self.spans.len();
        while k > 0
            invariant
                k <= self.spans@.len() && self.spans@ == was && spans_hold(was, ranges),
                self.ranges@ == ranges.push((row, base, end)) && ranges == old(self).ranges@,
            decreases k,
        {
            k -= 1;
            let (at, from, to) = self.spans[k];
            if at == row && from <= to && to <= base && base <= end && (to == base || base - to
                < self.grain && from % self.grain == 0 && base % self.grain == 0) {
                self.spans.set(k, (row, from, end));
                proof {
                    lemma_spans_more(was, self.spans@, ranges, (row, base, end), k as int);
                }
                return;
            }
        }
        self.spans.push((row, base, end));
        proof {
            lemma_spans_more(was, self.spans@, ranges, (row, base, end), was.len() as int);
        }
    }
}

/// A range that is clear of every span is clear of every range.
proof fn lemma_clear(spans: Seq<(u64, u64, u64)>, ranges: Seq<(u64, u64, u64)>, r: (u64, u64, u64))
    requires
        spans_hold(spans, ranges),
        forall|k: int| 0 <= k < spans.len() ==> clear_of(#[trigger] spans[k], r),
    ensures
        forall|i: int| 0 <= i < ranges.len() ==> clear_of(#[trigger] ranges[i], r),
{
    reveal(spans_hold);
    assert forall|i: int| 0 <= i < ranges.len() implies clear_of(#[trigger] ranges[i], r) by {
        assert(held(spans, ranges[i]));
        let k = choose|k: int| 0 <= k < spans.len() && in_span(#[trigger] spans[k], ranges[i]);
        assert(clear_of(spans[k], r));
    }
}

/// Span `k` grew, or a new one stands last, and holds `r`; the others are what they were.
proof fn lemma_spans_more(
    was: Seq<(u64, u64, u64)>,
    now: Seq<(u64, u64, u64)>,
    ranges: Seq<(u64, u64, u64)>,
    r: (u64, u64, u64),
    k: int,
)
    requires
        spans_hold(was, ranges) && was.len() <= now.len() && 0 <= k < now.len() && in_span(
            now[k],
            r,
        ),
        forall|j: int|
            0 <= j < was.len() ==> (#[trigger] now[j]).0 == was[j].0 && now[j].1 <= was[j].1
                && was[j].2 <= now[j].2,
    ensures
        spans_hold(now, ranges.push(r)),
{
    reveal(spans_hold);
    let all = ranges.push(r);
    assert forall|i: int| 0 <= i < all.len() implies held(now, #[trigger] all[i]) by {
        if i < ranges.len() {
            assert(held(was, ranges[i]));
            let j = choose|j: int| 0 <= j < was.len() && in_span(#[trigger] was[j], ranges[i]);
            assert(in_span(now[j], all[i]));
        } else {
            assert(in_span(now[k], all[i]));
        }
    }
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;

    /// The grain of these ranges.
    const PAGE: u64 = 4096;
    const PIECE: u64 = 128 << 10;
    const BLOCK: u64 = 64 << 20;
    const IN_A_BLOCK: u64 = BLOCK / PIECE;

    /// The bytes meet no span, and are a range more.
    fn add(s: &mut JoinedSpans, row: u64, at: u64, len: u64) -> bool {
        let none = s.meets_none(row, at, at + len);
        if none {
            s.join(row, at, at + len);
        }
        none
    }

    /// **Two hundred thousand slots make as many spans as blocks**, wherever the blocks lie, so the
    /// check of a new slot does not grow with the number of slots. Every slot is still seen:
    /// another one over any of them is refused.
    #[test]
    fn many_slots_are_a_span_a_block() {
        const SLOTS: u64 = 200_000;
        let blocks = SLOTS.div_ceil(IN_A_BLOCK);
        for falling in [false, true] {
            let mut s = JoinedSpans::none(PAGE);
            for i in 0..SLOTS {
                // Each block is cut from its start to its end; a page lies between two.
                let nth = if falling {
                    blocks - 1 - i / IN_A_BLOCK
                } else {
                    i / IN_A_BLOCK
                };
                let at = (1 << 40) + nth * (BLOCK + PAGE) + i % IN_A_BLOCK * PIECE;
                assert!(add(&mut s, 1, at, PIECE), "slot {i} lies over none");
            }
            assert_eq!(s.spans.len() as u64, blocks);
            for (_, from, to) in [
                s.spans[0],
                s.spans[s.spans.len() / 2],
                s.spans[s.spans.len() - 1],
            ] {
                for (at, len) in [
                    (from, 1),
                    (to - 1, 1),
                    (from + PIECE, PIECE),
                    (from - 1, 2),
                    (from - 1, to - from + 2),
                ] {
                    assert!(
                        !s.meets_none(1, at, at + len),
                        "{len} bytes at {at} lie over a slot"
                    );
                    assert!(s.meets_none(2, at, at + len), "on another row they do not");
                }
            }
        }
    }

    /// A range that begins where a span ends goes into it, and so does one that begins at the next
    /// page if both begin at a page. A range a whole page after the span, before it, or on another
    /// row gets a span of its own.
    #[test]
    fn a_range_joins_the_span_that_ends_just_before_it() {
        let mut s = JoinedSpans::none(PAGE);
        for (row, at, len) in [
            (1, PAGE, 1),
            (1, 2 * PAGE, 5),
            (1, 4 * PAGE, 1),
            (1, 0, 1),
            (1, 4 * PAGE + 1, 7),
            (2, 4 * PAGE + 8, 1),
            (1, u64::MAX - 1, 1),
        ] {
            assert!(add(&mut s, row, at, len), "{len} bytes at {at}");
        }
        let want = [
            (1, PAGE, 2 * PAGE + 5),
            (1, 4 * PAGE, 4 * PAGE + 8),
            (1, 0, 1),
            (2, 4 * PAGE + 8, 4 * PAGE + 9),
            (1, u64::MAX - 1, u64::MAX),
        ];
        assert_eq!(s.spans, want);
    }

    /// Ranges from a heap begin anywhere, and the free bytes between two of them can be given
    /// later.
    #[test]
    fn a_heap_may_fill_what_it_left_free() {
        let mut s = JoinedSpans::none(PAGE);
        for (at, len) in [
            (PAGE + 16, 100),
            (PAGE + 400, 50),
            (2 * PAGE, 64),
            (PAGE + 200, 20),
            (PAGE + 460, 30),
        ] {
            assert!(add(&mut s, 1, at, len), "{len} bytes at {at}");
        }
        assert!(!s.meets_none(1, PAGE + 219, PAGE + 220));
    }
}
