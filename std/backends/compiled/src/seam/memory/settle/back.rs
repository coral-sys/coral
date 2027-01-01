//! **The arrays that came back in place, for proofs.** A step gives the arrays that it took for
//! good their new bytes at once, so the list of what was laid is behind the owner.
//! [`Settling::came`] is the list with these bytes in their arrays, over the same ranges. The map
//! and the table stay, and the memory is right for the owner after the step (`lemma_came_right`).
#[cfg(verus_keep_ghost)]
use super::super::given_up::*;
#[cfg(verus_keep_ghost)]
use super::super::copy_moves::lemma_newest_by_ranges;
#[cfg(verus_keep_ghost)]
use super::super::launch::kept::*;
#[cfg(verus_keep_ghost)]
use super::super::launch::request::*;
#[cfg(verus_keep_ghost)]
use super::super::launch::spans::*;
#[cfg(verus_keep_ghost)]
use super::super::launch::Source;
#[cfg(verus_keep_ghost)]
use super::super::view::*;
#[cfg(verus_keep_ghost)]
use super::super::{Laid, LaidArray, RangeContents, Span};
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
use coral_backend_compiled_model::calls::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::laid::Laid as LaidBytes;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::laid::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::ranges::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_ranges::*;
#[cfg(verus_keep_ghost)]
use crate::seam::programs::*;
use super::results::Settling;
use vstd::prelude::*;

verus! {

/// Two ranges that share no byte, both with bytes, are two ranges.
proof fn lemma_meets_itself(a: Span)
    requires
        a.len > 0,
    ensures
        meet(a, a),
{
}

/// **Arrays over the same ranges under the same numbers** are as right, whatever their bytes: which
/// array is the newest is said by the ranges.
proof fn lemma_same_ranges(t: ToldRanges, laid2: Seq<LaidBytes>)
    requires
        tells(t) && list_right(t),
        laid2.len() == t.laid.len(),
        laid2[0] == t.laid[0],
        forall|j: int| 0 <= j < laid2.len() ==> (#[trigger] laid2[j]).at == t.laid[j].at,
        forall|j: int| 0 <= j < laid2.len() ==> laid_whole(#[trigger] laid2[j]),
    ensures
        tells(ToldRanges { laid: laid2, ..t }),
        list_right(ToldRanges { laid: laid2, ..t }),
{
    let t2 = ToldRanges { laid: laid2, ..t };
    assert forall|j: int| 0 <= j < t.laid.len() implies (#[trigger] t.laid[j]).at
        == laid2[j].at by {
        let _ = laid2[j];
    }
    assert(tells(t2)) by {
        reveal(tells);
        assert forall|x: int|
            newest(t2.laid, #[trigger] on(t.dev, x)) == newest(t.laid, on(t.dev, x)) by {
            lemma_newest_by_ranges(t.laid, t2.laid, on(t.dev, x));
        }
        assert forall|x: int| #[trigger] t2.map.of.contains_key(x) implies is_owner(
            t2,
            newest(t2.laid, on(t2.dev, x)),
            t2.map.of[x],
        ) by {
            lemma_newest(t.laid, on(t.dev, x));
            assert(is_owner(t, newest(t.laid, on(t.dev, x)), t.map.of[x]));
            let _ = laid2[newest(t.laid, on(t.dev, x))->0];
        }
    }
    reveal(list_right);
}

impl Settling {
    /// Result `g` came back in the array with the number `id`, which lies over just its range.
    // verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
    pub(super) open spec fn is_back(self, g: int, id: LaidId) -> bool {
        0 <= g < self.program.wire.gives@.len() && (argument_of(self.program.wire, g) matches Some(
            i,
        ) && self.launch.sources@[i] == Source::Laid(id))
    }

    /// The result that came back in the array `id`.
    #[verifier::opaque]
    pub(super) open spec fn back_in(self, id: Option<LaidId>) -> Option<int> {
        match id {
            Some(id) => last_of(
                |g: int| self.is_back(g, id),
                self.program.wire.gives@.len() as int,
            ),
            None => None,
        }
    }

    /// It came back there, and where none is named none did.
    pub(super) proof fn lemma_back_in(self, id: LaidId)
        ensures
            self.back_in(Some(id)) matches Some(g) ==> self.is_back(g, id),
            self.back_in(Some(id)) is None ==> forall|g: int| !#[trigger] self.is_back(g, id),
    {
        reveal(Settling::back_in);
        let p = |g: int| self.is_back(g, id);
        lemma_last_of(p, self.program.wire.gives@.len() as int);
        assert forall|g: int| self.back_in(Some(id)) is None implies !#[trigger] self.is_back(
            g,
            id,
        ) by {
            assert(p(g) == self.is_back(g, id));
        }
    }

    /// **What was laid, with the new bytes in the arrays that came back in place.**
    // verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
    pub(super) open spec fn came(self) -> Seq<LaidBytes> {
        let t = self.c.told();
        Seq::new(
            t.laid.len(),
            |j: int|
                match self.back_in(t.ids[j]) {
                    Some(g) => self.gives()[g],
                    None => t.laid[j],
                },
        )
    }

    /// Two results over one range are one.
    pub(super) proof fn lemma_one_result(self, g: int, g2: int)
        requires
            self.right(),
            0 <= g < self.program.wire.gives@.len(),
            0 <= g2 < self.program.wire.gives@.len(),
            meet(self.launch.results@[g], self.launch.results@[g2]),
        ensures
            g == g2,
    {
        self.lemma_shape();
        reveal(results_right);
        let (a, b) = (self.launch.results@[g], self.launch.results@[g2]);
        if g < g2 {
            assert(!meet(a, b));
        } else if g2 < g {
            assert(!meet(b, a));
        }
    }

    /// The array in which a result came back: it is in the table, and the map has all of its range
    /// as its own.
    pub(super) proof fn lemma_is_back(self, g: int, id: LaidId)
        requires
            self.right(),
            self.is_back(g, id),
        ensures
            self.back_in(Some(id)) == Some(g),
            self.c.map@.is_whole(
                self.launch.results@[g].at as int,
                self.launch.results@[g].len as int,
                id,
            ),
            self.c.laid@.contains_key(id.0),
            self.c.laid@[id.0] matches Laid::Array(array) && array.values@
                == self.all()[argument_of(self.program.wire, g)->0].values,
    {
        let i = argument_of(self.program.wire, g)->0;
        self.lemma_shape();
        self.lemma_in_place(g, i);
        self.lemma_over(g);
        let _ = self.lemma_argument(i);
        self.lemma_back_in(id);
        let g2 = self.back_in(Some(id))->0;
        let i2 = argument_of(self.program.wire, g2)->0;
        self.lemma_in_place(g2, i2);
        self.lemma_over(g2);
        let (a, b) = (self.launch.results@[g], self.launch.results@[g2]);
        self.lemma_one_range(a, b, id);
        lemma_meets_itself(a);
        self.lemma_one_result(g, g2);
    }

    /// One array lies over just one range.
    proof fn lemma_one_range(self, a: Span, b: Span, id: LaidId)
        requires
            self.right(),
            a.len > 0 && b.len > 0,
            self.c.map@.is_whole(a.at as int, a.len as int, id),
            self.c.map@.is_whole(b.at as int, b.len as int, id),
        ensures
            a == b,
    {
        self.lemma_shape();
        let t = self.c.told();
        self.c.lemma_parts(self.was.owner, self.dev());
        assert(lives(t.map.of, id)) by {
            reveal(lives);
            reveal(RangeView::is_whole);
            assert(t.map.of.contains_key(a.at as int));
        }
        let i = lemma_place_of(t, id);
        lemma_whole(t, a.at as int, a.len as int, id);
        lemma_whole(t, b.at as int, b.len as int, id);
        let _ = t.laid[i];
    }

    /// The place of the array `id` in the list, in which result `g` came back: over the result's
    /// range.
    pub(super) proof fn lemma_back_place(self, g: int, id: LaidId) -> (j: int)
        requires
            self.right(),
            self.is_back(g, id),
        ensures
            0 < j < self.c.told().laid.len(),
            self.c.told().ids[j] == Some(id),
            self.c.told().laid[j].at == self.gives()[g].at,
            self.came()[j] == self.gives()[g],
            holds_all(self.was.owner, self.c.laid@[id.0], self.c.told().laid[j]),
            laid_whole(self.gives()[g]),
            forall|x: coral_spec::execution::memory::Addr| #[trigger]
                covers(self.gives()[g], x) ==> newest(self.c.told().laid, x) == Some(j),
    {
        self.lemma_shape();
        self.lemma_is_back(g, id);
        self.lemma_over(g);
        let t = self.c.told();
        let span = self.launch.results@[g];
        self.c.lemma_parts(self.was.owner, self.dev());
        let j = self.c.lemma_at_number(self.was.owner, self.dev(), id);
        lemma_whole(t, span.at as int, span.len as int, id);
        let _ = t.laid[j];
        assert forall|x: coral_spec::execution::memory::Addr| #[trigger]
            covers(self.gives()[g], x) implies newest(t.laid, x) == Some(j) by {
            reveal(RangeView::is_whole);
            assert(t.map.of.contains_key(x.offset));
            assert(x == on(t.dev, x.offset));
            lemma_told_at(t, j, x.offset);
        }
        j
    }

    /// Array `j` of the list has the range that it had, a byte for each address, and its old bytes
    /// if nothing came back in it.
    pub(super) proof fn lemma_came_at(self, j: int)
        requires
            self.right(),
            0 <= j < self.c.told().laid.len(),
        ensures
            self.came()[j].at == self.c.told().laid[j].at,
            laid_whole(self.came()[j]),
            self.back_in(self.c.told().ids[j]) is None ==> self.came()[j] == self.c.told().laid[j],
            self.back_in(self.c.told().ids[j]) matches Some(g) ==> self.is_back(
                g,
                self.c.told().ids[j]->0,
            ) && j > 0,
    {
        self.lemma_shape();
        let t = self.c.told();
        self.c.lemma_parts(self.was.owner, self.dev());
        match self.back_in(t.ids[j]) {
            Some(g) => {
                let id = t.ids[j]->0;
                assert(t.ids[j] == Some(id)) by {
                    reveal(Settling::back_in);
                }
                self.lemma_back_in(id);
                let k = self.lemma_back_place(g, id);
                assert(k == j) by {
                    reveal(tells);
                    reveal(ids_rise);
                    assert(t.ids[k] == t.ids[j]);
                }
            },
            None => {
                reveal(list_right);
            },
        }
    }

    /// An array of the table in which nothing came back has none of the values that the program
    /// took for good.
    proof fn lemma_not_back(self, id: LaidId, x: DeviceValue)
        requires
            self.right(),
            self.c.laid@.contains_key(id.0),
            entry_lists(self.c.laid@[id.0]).contains(x),
            self.back_in(Some(id)) is None,
        ensures
            forall|i: int|
                0 <= i < self.program.wire.takes@.len() && self.program.wire.takes@[i].donated
                    ==> !listed((#[trigger] self.all()[i]).values).contains(x),
    {
        self.lemma_shape();
        self.c.lemma_parts(self.was.owner, self.dev());
        let laid = self.c.laid@;
        assert forall|i: int|
            0 <= i < self.program.wire.takes@.len()
                && self.program.wire.takes@[i].donated implies !listed(
            (#[trigger] self.all()[i]).values,
        ).contains(x) by {
            if listed(self.all()[i].values).contains(x) {
                let _ = self.lemma_argument(i);
                let _ = self.launch.sources@[i];
                assert(is_placed(
                    self.c.map@,
                    self.made,
                    self.launch.sources@[i],
                    self.launch.arguments@[i],
                )) by {
                    reveal(sources_placed);
                }
                match self.launch.sources@[i] {
                    Source::Laid(id2) => {
                        assert(entry_lists(laid[id2.0]).contains(x));
                        self.lemma_one_entry(id.0, id2.0, x);
                        assert(id == id2);
                        reveal(taken_back);
                        let g = choose|g: int|
                            0 <= g < self.program.wire.gives@.len() && #[trigger] argument_of(
                                self.program.wire,
                                g,
                            ) == Some(i);
                        assert(self.is_back(g, id));
                        self.lemma_back_in(id);
                    },
                    Source::Zeros(k) => {
                        lemma_named_by_entry(laid, id.0, x);
                        reveal(made_apart);
                        let _ = self.made[k as int];
                    },
                    Source::Cut(..) => {},
                }
            }
        }
    }

    /// One value is listed by one entry.
    proof fn lemma_one_entry(self, n: u64, m: u64, x: DeviceValue)
        requires
            values_once(self.c.laid@),
            self.c.laid@.contains_key(n) && entry_lists(self.c.laid@[n]).contains(x),
            self.c.laid@.contains_key(m) && entry_lists(self.c.laid@[m]).contains(x),
        ensures
            n == m,
    {
        let laid = self.c.laid@;
        lemma_lists_at(laid, n, x);
        lemma_lists_at(laid, m, x);
        reveal(super::super::moves::names_at);
        let p = choose|p: ValuePlace| p.id == n && #[trigger] value_at(laid, p) == Some(x);
        let q = choose|q: ValuePlace| q.id == m && #[trigger] value_at(laid, q) == Some(x);
        reveal(values_once);
        assert(value_at(laid, p) == value_at(laid, q));
    }

    /// The entry of an array in which result `g` came back holds the result.
    proof fn lemma_back_holds(self, g: int, id: LaidId, had: LaidBytes)
        requires
            self.right(),
            self.is_back(g, id),
            holds_all(self.was.owner, self.c.laid@[id.0], had),
            had.at == self.gives()[g].at,
        ensures
            holds_all(self.after, self.c.laid@[id.0], self.gives()[g]),
    {
        self.lemma_shape();
        self.lemma_is_back(g, id);
        let i = argument_of(self.program.wire, g)->0;
        self.lemma_back(g, i);
        reveal(holds_all);
        let array = self.c.laid@[id.0]->Array_0;
        lemma_hold_new(
            self.was.owner,
            self.after,
            array.wire,
            array.values@,
            had.bytes,
            self.gives()[g].bytes,
        );
    }

    /// An entry in which nothing came back holds what it held.
    proof fn lemma_kept_holds(self, id: LaidId, a: LaidBytes)
        requires
            self.right(),
            self.c.laid@.contains_key(id.0),
            self.back_in(Some(id)) is None,
            holds_all(self.was.owner, self.c.laid@[id.0], a),
            news_there(self.program.wire, self.was.request, self.p().gives, self.fresh()),
        ensures
            holds_all(self.after, self.c.laid@[id.0], a),
    {
        self.lemma_shape();
        let (o, laid) = (self.was.owner, self.c.laid@);
        assert forall|p: ValuePlace|
            p.id == id.0 && (#[trigger] value_at(
                laid,
                p,
            )) is Some implies self.after.values.contains_key(value_at(laid, p)->0)
            && self.after.values[value_at(laid, p)->0] == o.values[value_at(laid, p)->0] by {
            let x = value_at(laid, p)->0;
            super::super::moves::lemma_entry_owned(o, laid, id.0, a, p);
            assert(super::super::moves::names_at(laid, id.0, x)) by {
                reveal(super::super::moves::names_at);
            }
            lemma_lists_at(laid, id.0, x);
            self.lemma_not_back(id, x);
            self.lemma_others(x);
        }
        lemma_entry_stays(o, self.after, laid, id.0, a);
    }

    /// **With the new bytes in their arrays the memory is right for the owner that the step left.**
    pub(super) proof fn lemma_came_right(self, m2: &RangeContents)
        requires
            self.right(),
            news_there(self.program.wire, self.was.request, self.p().gives, self.fresh()),
            m2.told() == (ToldRanges { laid: self.came(), ..self.c.told() }),
            m2.laid@ == self.c.laid@ && m2.map@ == self.c.map@ && m2.next == self.c.next,
        ensures
            m2.wf(self.after, self.dev()),
    {
        self.lemma_shape();
        let (t, laid) = (self.c.told(), self.c.laid@);
        let t2 = ToldRanges { laid: self.came(), ..t };
        self.c.lemma_parts(self.was.owner, self.dev());
        assert(t.laid.len() > 0 && t.laid.len() == t.ids.len()) by {
            reveal(list_right);
        }
        assert forall|j: int| 0 <= j < t2.laid.len() implies (#[trigger] t2.laid[j]).at
            == t.laid[j].at && laid_whole(t2.laid[j]) by {
            self.lemma_came_at(j);
        }
        self.lemma_came_at(0);
        lemma_same_ranges(t, t2.laid);
        assert(numbers_right(t2, laid)) by {
            reveal(numbers_right);
        }
        assert forall|j: int| #![trigger t2.ids[j]] 0 <= j < t2.ids.len() implies entry_holds(
            self.after,
            t2,
            laid,
            j,
        ) by {
            if t.ids[j] is Some && laid.contains_key((t.ids[j]->0).0) {
                let id = t.ids[j]->0;
                self.lemma_came_at(j);
                assert(entry_holds(self.was.owner, t, laid, j)) by {
                    reveal(entries_hold);
                }
                match self.back_in(t.ids[j]) {
                    Some(g) => {
                        self.lemma_back_holds(g, id, t.laid[j]);
                    },
                    None => {
                        self.lemma_kept_holds(id, t.laid[j]);
                    },
                }
            }
        }
        assert(entries_hold(self.after, t2, laid)) by {
            reveal(entries_hold);
        }
        reveal(memory_right);
        reveal(RangeContents::wf);
    }
}

} // verus!
