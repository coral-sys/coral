//! **All that a launch lays, for proofs** ([`Settling::layings`]): first the zeros that it made,
//! then its results. They are ready to be laid (`lemma_all_ready`), and once they are the memory is
//! the one before with every result over its range (`lemma_memory_after`).
#[cfg(verus_keep_ghost)]
use super::super::copy_moves::lemma_newest_by_ranges;
#[cfg(verus_keep_ghost)]
use super::super::given_up::*;
#[cfg(verus_keep_ghost)]
use super::super::launch::deals::*;
#[cfg(verus_keep_ghost)]
use super::super::launch::kept::*;
#[cfg(verus_keep_ghost)]
use super::super::launch::spans::*;
#[cfg(verus_keep_ghost)]
use super::super::launch::{Made, Source};
#[cfg(verus_keep_ghost)]
use super::super::view::*;
#[cfg(verus_keep_ghost)]
use super::super::Span;
#[cfg(verus_keep_ghost)]
use super::counted::*;
#[cfg(verus_keep_ghost)]
use super::layings::*;
#[cfg(verus_keep_ghost)]
use super::results::*;
#[cfg(verus_keep_ghost)]
use super::sent::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_fit::data::*;
#[cfg(verus_keep_ghost)]
use crate::own::view::*;
#[cfg(verus_keep_ghost)]
use crate::own::DeviceValue;
#[cfg(verus_keep_ghost)]
use crate::seam::programs::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::calls::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::laid::Laid as LaidBytes;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::laid::*;
#[cfg(verus_keep_ghost)]
use coral_plan_schema::program::ProgramGivesWire;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
use super::results::Settling;
use vstd::prelude::*;

verus! {

/// The list begins with the zeros that were made.
#[verifier::opaque]
pub(super) open spec fn begins_with(s: Seq<Laying>, made: Seq<Made>) -> bool {
    &&& made.len() <= s.len()
    &&& forall|k: int|
        0 <= k < made.len() ==> (#[trigger] s[k]).span == made[k].span && s[k].wire
            == made[k].array.wire && s[k].values == made[k].array.values@ && s[k].lies
            == made[k].donated
}

/// The list ends with the results, each over its range; one that is a new array is laid.
#[verifier::opaque]
pub(super) open spec fn ends_with(
    s: Seq<Laying>,
    gives: Seq<ProgramGivesWire>,
    results: Seq<Span>,
) -> bool {
    &&& gives.len() <= s.len() && results.len() == gives.len()
    &&& forall|g: int|
        #![trigger gives[g]]
        0 <= g < gives.len() ==> ({
            let y = s[s.len() - gives.len() + g];
            y.span == results[g] && y.wire == gives[g].array && y.lies == (gives[g].into is Fresh)
        })
}

impl Settling {
    /// Result `g` came back in the zeros of place `k`.
    // verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
    pub(super) open spec fn is_in_zeros(self, g: int, k: int) -> bool {
        0 <= g < self.outs().len() && (argument_of(self.program.wire, g) matches Some(i)
            && self.launch.sources@[i] == Source::Zeros(k as usize))
    }

    /// The result that came back in the zeros of place `k`.
    #[verifier::opaque]
    pub(super) open spec fn in_zeros(self, k: int) -> int {
        last_of(|g: int| self.is_in_zeros(g, k), self.outs().len() as int)->0
    }

    /// The zeros of place `k`, with the result that came back in them.
    // verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
    pub(super) open spec fn zeros_laying(self, k: int) -> Laying {
        Laying {
            span: self.made[k].span,
            wire: self.made[k].array.wire,
            values: self.made[k].array.values@,
            over: self.gives()[self.in_zeros(k)],
            lies: self.made[k].donated,
        }
    }

    /// Result `g`, which is laid if it is a new array.
    // verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
    pub(super) open spec fn new_laying(self, g: int) -> Laying {
        Laying {
            span: self.launch.results@[g],
            wire: self.outs()[g].array,
            values: self.news(g),
            over: self.gives()[g],
            lies: self.outs()[g].into is Fresh,
        }
    }

    /// Array `k` of all that the launch lays.
    // verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
    pub(super) open spec fn laying(self, k: int) -> Laying {
        if k < self.made.len() {
            self.zeros_laying(k)
        } else {
            self.new_laying(k - self.made.len())
        }
    }

    /// **All that the launch lays**, in this order.
    // verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
    pub(super) open spec fn layings(self) -> Seq<Laying> {
        Seq::new(self.made.len() + self.outs().len(), |k: int| self.laying(k))
    }

    /// The list begins with the zeros.
    pub(super) proof fn lemma_begins(self)
        ensures
            begins_with(self.layings(), self.made),
    {
        reveal(begins_with);
    }

    /// The list ends with the results.
    pub(super) proof fn lemma_ends(self)
        requires
            self.right(),
        ensures
            ends_with(self.layings(), self.outs(), self.launch.results@),
    {
        self.lemma_shape();
        reveal(ends_with);
    }

    /// Zeros that the program took for good have a result in them, over their range.
    proof fn lemma_in_zeros(self, k: int)
        requires
            self.right(),
            0 <= k < self.made.len(),
            self.made[k].donated,
        ensures
            self.is_in_zeros(self.in_zeros(k), k),
            self.made[k].span == self.launch.results@[self.in_zeros(k)],
            self.all()[argument_of(self.program.wire, self.in_zeros(k))->0].values
                == self.made[k].array.values@,
    {
        self.lemma_shape();
        let i = choose|i: int|
            0 <= i < self.launch.sources@.len() && self.program.wire.takes@[i].donated
                && #[trigger] self.launch.sources@[i] == Source::Zeros(k as usize);
        assert(0 <= i < self.launch.sources@.len() && self.program.wire.takes@[i].donated
            && self.launch.sources@[i] == Source::Zeros(k as usize)) by {
            reveal(sources_placed);
            let _ = self.made[k];
        }
        reveal(taken_back);
        let g = choose|g: int|
            0 <= g < self.outs().len() && #[trigger] argument_of(self.program.wire, g) == Some(i);
        assert(self.is_in_zeros(g, k));
        reveal(Settling::in_zeros);
        let p = |g: int| self.is_in_zeros(g, k);
        lemma_last_of(p, self.outs().len() as int);
        assert(p(g));
        let g2 = self.in_zeros(k);
        let i2 = argument_of(self.program.wire, g2)->0;
        self.lemma_in_place(g2, i2);
        let _ = self.lemma_argument(i2);
    }

    /// **Zeros that the program took for good hold their result now**, and may be laid.
    proof fn lemma_zeros_ready(self, k: int)
        requires
            self.right(),
            0 <= k < self.made.len(),
            self.made[k].donated,
        ensures
            is_ready(self.after, self.dev(), self.laying(k)),
    {
        self.lemma_shape();
        self.lemma_in_zeros(k);
        let (g, one) = (self.in_zeros(k), self.made[k]);
        let i = argument_of(self.program.wire, g)->0;
        self.lemma_back(g, i);
        self.lemma_over(g);
        let want = LaidBytesAt { m: self.c.mem(), dev: self.dev(), span: one.span };
        assert(made_right(self.was.owner, want, one)) by {
            reveal(made_apart);
        }
        reveal(made_right);
        lemma_hold_new(
            self.was.owner,
            self.after,
            one.array.wire,
            one.array.values@,
            want.bytes(),
            self.gives()[g].bytes,
        );
        reveal(is_ready);
    }

    /// **A new result may be laid.**
    proof fn lemma_new_ready(self, g: int)
        requires
            self.right(),
            self.fits(),
            0 <= g < self.outs().len(),
            self.outs()[g].into is Fresh,
        ensures
            is_ready(self.after, self.dev(), self.laying(self.made.len() + g)),
    {
        self.lemma_shape();
        self.lemma_over(g);
        let ch = self.lemma_new(g);
        let (w, values) = (self.outs()[g].array, self.news(g));
        assert(is_whole(w.place)) by {
            reveal(ported);
            assert(on_one_chip(self.outs()[g].array.place, self.program.wire.mesh as int));
        }
        assert(values_hold(self.after, w, values, self.gives()[g].bytes)) by {
            assert forall|c: int|
                0 <= c < self.after.chips && #[trigger] chips_of(
                    w.place,
                    self.after.chips,
                ).contains(c) implies has_chip(values, c) by {
                reveal(one_chip_each);
                assert(self.p().gives[g].chips.contains(c) && self.p().gives[g].chips.contains(ch));
                reveal(has_chip);
                assert(values[0].0 == c);
            }
            reveal(values_hold);
        }
        assert(each_once(values)) by {
            reveal(each_once);
        }
        reveal(is_ready);
    }

    /// The values of what is laid: of zeros they were the owner's before the step, and the memory
    /// names none of them; of a new result there is one, which the owner did not have.
    proof fn lemma_values(self, k: int, x: DeviceValue)
        requires
            self.right(),
            self.fits(),
            0 <= k < self.layings().len(),
            listed(self.laying(k).values).contains(x),
        ensures
            k < self.made.len() ==> self.was.owner.values.contains_key(x),
            k >= self.made.len() ==> !self.was.owner.values.contains_key(x) && self.outs()[k
                - self.made.len()].into is Fresh && x == self.news(k - self.made.len())[0].1,
            !named(self.c.laid@).contains(x),
    {
        self.lemma_shape();
        if k < self.made.len() {
            let one = self.made[k];
            let want = LaidBytesAt { m: self.c.mem(), dev: self.dev(), span: one.span };
            assert(made_right(self.was.owner, want, one) && listed(one.array.values@).disjoint(
                named(self.c.laid@),
            )) by {
                reveal(made_apart);
            }
            reveal(made_right);
            lemma_held_owned(self.was.owner, one.array.wire, one.array.values@, want.bytes());
        } else {
            let g = k - self.made.len();
            reveal(listed);
            if self.outs()[g].into is Fresh {
                let _ = self.lemma_new(g);
            } else {
                lemma_no_new_list(self.outs(), self.after.chips, self.fresh(), g, self.after.chips);
            }
            if named(self.c.laid@).contains(x) {
                reveal(named);
                self.c.lemma_named(self.was.owner, self.dev(), x);
            }
        }
    }

    /// No value stands in two of them.
    proof fn lemma_two_apart(self, j: int, k: int)
        requires
            self.right(),
            self.fits(),
            0 <= j < k < self.layings().len(),
        ensures
            listed(self.laying(j).values).disjoint(listed(self.laying(k).values)),
    {
        self.lemma_shape();
        assert forall|x: DeviceValue| listed(self.laying(j).values).contains(x) implies !listed(
            self.laying(k).values,
        ).contains(x) by {
            if listed(self.laying(k).values).contains(x) {
                self.lemma_values(j, x);
                self.lemma_values(k, x);
                let m = self.made.len() as int;
                if k < m {
                    reveal(made_apart);
                    assert(listed(self.made[j].array.values@).disjoint(
                        listed(self.made[k].array.values@),
                    ));
                } else if j >= m {
                    self.lemma_news_apart(j - m, k - m);
                }
            }
        }
    }

    /// **All of them are ready.**
    pub(super) proof fn lemma_all_ready(self)
        requires
            self.right(),
            self.fits(),
        ensures
            all_ready(self.after, self.dev(), named(self.c.laid@), self.layings(), 0),
    {
        let (s, m) = (self.layings(), self.made.len() as int);
        assert forall|j: int| 0 <= j < s.len() && (#[trigger] s[j]).lies implies is_ready(
            self.after,
            self.dev(),
            s[j],
        ) by {
            if j < m {
                self.lemma_zeros_ready(j);
            } else {
                self.lemma_new_ready(j - m);
            }
        }
        assert forall|j: int| 0 <= j < s.len() implies listed((#[trigger] s[j]).values).disjoint(
            named(self.c.laid@),
        ) by {
            assert forall|x: DeviceValue| listed(s[j].values).contains(x) implies !named(
                self.c.laid@,
            ).contains(x) by {
                self.lemma_values(j, x);
            }
        }
        assert forall|i: int, j: int| 0 <= i < j < s.len() implies listed(
            (#[trigger] s[i]).values,
        ).disjoint(listed((#[trigger] s[j]).values)) by {
            self.lemma_two_apart(i, j);
        }
        reveal(all_ready);
    }

    // ------------------------------------------------------------ the memory
    /// All that is laid is a result.
    proof fn lemma_only_results(self)
        requires
            self.right(),
        ensures
            forall|m: int|
                0 <= m < laid_of(self.layings(), self.layings().len() as int).len()
                    ==> self.gives().contains(
                    #[trigger] laid_of(self.layings(), self.layings().len() as int)[m],
                ),
    {
        let (s, n) = (self.layings(), self.layings().len() as int);
        let more = laid_of(s, n);
        lemma_laid_of(s, n);
        assert forall|m: int| 0 <= m < more.len() implies self.gives().contains(
            #[trigger] more[m],
        ) by {
            assert(is_one_of(s, n, more[m]));
            reveal(is_one_of);
            let k = choose|k: int| 0 <= k < n && (#[trigger] s[k]).lies && s[k].over == more[m];
            let g = if k < self.made.len() {
                self.lemma_in_zeros(k);
                self.in_zeros(k)
            } else {
                k - self.made.len()
            };
            self.lemma_over(g);
            assert(self.gives()[g] == more[m]);
        }
    }

    /// Two results share no address.
    proof fn lemma_results_apart(self)
        requires
            self.right(),
        ensures
            self.gives().len() == self.outs().len(),
            forall|g: int, g2: int|
                0 <= g < g2 < self.gives().len() ==> (
                #[trigger] self.gives()[g]).at.addrs().disjoint(
                    (#[trigger] self.gives()[g2]).at.addrs(),
                ),
    {
        assert(self.gives().len() == self.outs().len());
        assert forall|g: int, g2: int| 0 <= g < g2 < self.gives().len() implies (
        #[trigger] self.gives()[g]).at.addrs().disjoint(
            (#[trigger] self.gives()[g2]).at.addrs(),
        ) by {
            self.lemma_over(g);
            self.lemma_over(g2);
            let (a, b) = (self.launch.results@[g], self.launch.results@[g2]);
            if meet(a, b) {
                self.lemma_one_result(g, g2);
            }
        }
    }

    /// The array of the list `came` that is the newest at an address is the one that was before.
    proof fn lemma_came_newest(self, x: Addr)
        requires
            self.right(),
        ensures
            newest(self.came(), x) == newest(self.c.told().laid, x),
    {
        let laid = self.c.told().laid;
        assert forall|j: int| 0 <= j < laid.len() implies (#[trigger] laid[j]).at
            == self.came()[j].at by {
            self.lemma_came_at(j);
        }
        lemma_newest_by_ranges(laid, self.came(), x);
    }

    /// A result that is not laid came back in an array that lies there: at each of its addresses
    /// that array is the newest.
    proof fn lemma_laid_or_back(self, g: int, x: Addr)
        requires
            self.right(),
            0 <= g < self.outs().len(),
            covers(self.gives()[g], x),
            newest(laid_of(self.layings(), self.layings().len() as int), x) is None,
        ensures
            newest(self.came(), x) matches Some(j) && self.came()[j] == self.gives()[g],
    {
        let (s, n) = (self.layings(), self.layings().len() as int);
        let more = laid_of(s, n);
        self.lemma_shape();
        lemma_laid_of(s, n);
        lemma_newest(more, x);
        if more.contains(self.gives()[g]) {
            let m = choose|m: int| 0 <= m < more.len() && more[m] == self.gives()[g];
            assert(!covers(more[m], x));
        }
        match argument_of(self.program.wire, g) {
            None => {
                let k = self.made.len() + g;
                assert(s[k].lies && s[k].over == self.gives()[g]);
            },
            Some(i) => {
                self.lemma_in_place(g, i);
                self.lemma_over(g);
                match self.launch.sources@[i] {
                    Source::Zeros(at) => {
                        let k = at as int;
                        assert(self.is_in_zeros(g, k));
                        self.lemma_in_zeros(k);
                        self.lemma_one_result(g, self.in_zeros(k));
                        assert(s[k].lies && s[k].over == self.gives()[g]);
                    },
                    Source::Laid(id) => {
                        assert(self.is_back(g, id));
                        let _ = self.lemma_back_place(g, id);
                        self.lemma_came_newest(x);
                    },
                    Source::Cut(..) => {},
                }
            },
        }
    }

    /// Where no result lies the list has the array that it had.
    proof fn lemma_elsewhere(self, x: Addr)
        requires
            self.right(),
            newest(self.gives(), x) is None,
        ensures
            newest(self.came(), x) == newest(self.c.told().laid, x),
            newest(self.c.told().laid, x) matches Some(j) ==> self.came()[j]
                == self.c.told().laid[j],
    {
        let laid = self.c.told().laid;
        self.lemma_came_newest(x);
        lemma_newest(laid, x);
        lemma_newest(self.gives(), x);
        self.lemma_results_apart();
        if let Some(j) = newest(laid, x) {
            self.lemma_came_at(j);
            if let Some(g) = self.back_in(self.c.told().ids[j]) {
                assert(self.came()[j] == self.gives()[g]);
                assert(!covers(self.gives()[g], x));
            }
        }
    }

    /// **Once all of them are laid the memory is the one before the launch with every result over
    /// its range.**
    pub(super) proof fn lemma_memory_after(self)
        requires
            self.right(),
        ensures
            mem_of(self.came() + laid_of(self.layings(), self.layings().len() as int)) == mem_of(
                self.c.told().laid + self.gives(),
            ),
    {
        let more = laid_of(self.layings(), self.layings().len() as int);
        let (base, had, all) = (self.came(), self.c.told().laid, self.gives());
        self.lemma_only_results();
        self.lemma_results_apart();
        assert forall|x: Addr|
            (#[trigger] newest(all, x)) is Some && newest(more, x) is None implies (newest(
            base,
            x,
        ) matches Some(j) && base[j] == all[newest(all, x)->0]) by {
            lemma_newest(all, x);
            self.lemma_laid_or_back(newest(all, x)->0, x);
        }
        assert forall|x: Addr| (#[trigger] newest(all, x)) is None implies newest(base, x)
            == newest(had, x) && (newest(had, x) matches Some(j) ==> base[j] == had[j]) by {
            self.lemma_elsewhere(x);
        }
        lemma_one_memory(base, had, more, all);
    }
}

} // verus!
