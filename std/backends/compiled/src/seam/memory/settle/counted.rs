//! **Which new value is whose, for proofs.** The owner gives the new values chip by chip, and for
//! each chip in the order of the results ([`counted`]). `by_result` gives each result its own
//! ([`new_list`]).
#[cfg(verus_keep_ghost)]
use super::super::launch::deals::*;
#[cfg(verus_keep_ghost)]
use super::results::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_fit::data::*;
#[cfg(verus_keep_ghost)]
use crate::own::view::*;
#[cfg(verus_keep_ghost)]
use crate::own::{DeviceValue, ResultGoes};
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::calls::*;
#[cfg(verus_keep_ghost)]
use coral_plan_schema::program::ProgramGivesWire;
use super::results::Settling;
use vstd::prelude::*;

verus! {

/// Chip `ch` of `mesh` gets result `g`, in a new array.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub(super) open spec fn is_new_on(
    gives: Seq<ProgramGivesWire>,
    mesh: int,
    ch: int,
    g: int,
) -> bool {
    gives[g].into is Fresh && chips_of(gives[g].array.place, mesh).contains(ch)
}

/// How many new arrays come before result `g` of chip `ch`.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub(super) open spec fn counted(gives: Seq<ProgramGivesWire>, mesh: int, ch: int, g: int) -> int
    decreases ch, g,
{
    if g > 0 {
        counted(gives, mesh, ch, g - 1) + if is_new_on(gives, mesh, ch, g - 1) {
            1int
        } else {
            0
        }
    } else if ch > 0 {
        counted(gives, mesh, ch - 1, gives.len() as int)
    } else {
        0
    }
}

/// The new arrays of result `g` on the first `n` chips.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub(super) open spec fn new_list(
    gives: Seq<ProgramGivesWire>,
    mesh: int,
    fresh: Seq<DeviceValue>,
    g: int,
    n: int,
) -> Seq<(usize, DeviceValue)>
    decreases n,
{
    if n <= 0 {
        Seq::empty()
    } else {
        let before = new_list(gives, mesh, fresh, g, n - 1);
        if is_new_on(gives, mesh, n - 1, g) {
            before.push(((n - 1) as usize, fresh[counted(gives, mesh, n - 1, g)]))
        } else {
            before
        }
    }
}

/// The first `n` chips and the first `at` results of chip `n` have a value for each new array.
#[verifier::opaque]
pub(super) open spec fn news_fit(
    gives: Seq<ProgramGivesWire>,
    mesh: int,
    fresh: Seq<DeviceValue>,
    n: int,
    at: int,
) -> bool {
    forall|ch: int, g: int|
        0 <= g < gives.len() && 0 <= ch && (ch < n || (ch == n && g < at)) && #[trigger] is_new_on(
            gives,
            mesh,
            ch,
            g,
        ) ==> counted(gives, mesh, ch, g) < fresh.len()
}

/// One more result of the chip.
pub(super) proof fn lemma_news_fit(
    gives: Seq<ProgramGivesWire>,
    mesh: int,
    fresh: Seq<DeviceValue>,
    n: int,
    at: int,
)
    requires
        news_fit(gives, mesh, fresh, n, at),
        is_new_on(gives, mesh, n, at) ==> counted(gives, mesh, n, at) < fresh.len(),
    ensures
        news_fit(gives, mesh, fresh, n, at + 1),
{
    reveal(news_fit);
}

/// No new array comes before the first.
proof fn lemma_counted_pos(gives: Seq<ProgramGivesWire>, mesh: int, ch: int, g: int)
    ensures
        counted(gives, mesh, ch, g) >= 0,
    decreases ch, g,
{
    if g > 0 {
        lemma_counted_pos(gives, mesh, ch, g - 1);
    } else if ch > 0 {
        lemma_counted_pos(gives, mesh, ch - 1, gives.len() as int);
    }
}

/// A new array is counted before all that come after it.
pub(super) proof fn lemma_counted_rise(
    gives: Seq<ProgramGivesWire>,
    mesh: int,
    ch: int,
    g: int,
    ch2: int,
    g2: int,
)
    requires
        0 <= ch,
        0 <= g < gives.len(),
        0 <= g2 <= gives.len(),
        ch < ch2 || (ch == ch2 && g < g2),
        is_new_on(gives, mesh, ch, g),
    ensures
        0 <= counted(gives, mesh, ch, g) < counted(gives, mesh, ch2, g2),
    decreases ch2, g2,
{
    lemma_counted_pos(gives, mesh, ch, g);
    if g2 > 0 {
        if !(ch == ch2 && g == g2 - 1) {
            lemma_counted_rise(gives, mesh, ch, g, ch2, g2 - 1);
        }
    } else {
        lemma_counted_rise(gives, mesh, ch, g, ch2 - 1, gives.len() as int);
    }
}

/// A result on one chip alone has one new array.
proof fn lemma_new_list(
    gives: Seq<ProgramGivesWire>,
    mesh: int,
    fresh: Seq<DeviceValue>,
    g: int,
    ch: int,
    n: int,
)
    requires
        0 <= ch,
        is_new_on(gives, mesh, ch, g),
        forall|c: int| 0 <= c < n && #[trigger] is_new_on(gives, mesh, c, g) ==> c == ch,
    ensures
        new_list(gives, mesh, fresh, g, n) == if ch < n {
            seq![(ch as usize, fresh[counted(gives, mesh, ch, g)])]
        } else {
            Seq::empty()
        },
    decreases n,
{
    if n > 0 {
        lemma_new_list(gives, mesh, fresh, g, ch, n - 1);
        let before = new_list(gives, mesh, fresh, g, n - 1);
        if n - 1 == ch {
            assert(before.push((ch as usize, fresh[counted(gives, mesh, ch, g)])) =~= seq![
                (ch as usize, fresh[counted(gives, mesh, ch, g)]),
            ]);
        } else {
            assert(!is_new_on(gives, mesh, n - 1, g));
        }
    }
}

/// A result that comes back in place has no new array.
pub(super) proof fn lemma_no_new_list(
    gives: Seq<ProgramGivesWire>,
    mesh: int,
    fresh: Seq<DeviceValue>,
    g: int,
    n: int,
)
    requires
        !(gives[g].into is Fresh),
    ensures
        new_list(gives, mesh, fresh, g, n) == Seq::<(usize, DeviceValue)>::empty(),
    decreases n,
{
    if n > 0 {
        lemma_no_new_list(gives, mesh, fresh, g, n - 1);
    }
}

impl Settling {
    /// The results as the program's data has them.
    // verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
    pub(super) open spec fn outs(self) -> Seq<ProgramGivesWire> {
        self.program.wire.gives@
    }

    /// The new arrays of result `g`.
    // verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
    pub(super) open spec fn news(self, g: int) -> Seq<(usize, DeviceValue)> {
        new_list(self.outs(), self.after.chips, self.fresh(), g, self.after.chips)
    }

    /// There is a new value for each new array.
    // verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
    pub(super) open spec fn fits(self) -> bool {
        news_fit(self.outs(), self.after.chips, self.fresh(), self.after.chips, 0)
    }

    /// The owner counts the new values as `by_result` does.
    proof fn lemma_counts(self, ch: int, g: int)
        requires
            self.right(),
            0 <= ch < self.after.chips,
            0 <= g <= self.outs().len(),
        ensures
            new_before(self.was.request, ch, place_on(self.p().gives, ch, g)) == counted(
                self.outs(),
                self.after.chips,
                ch,
                g,
            ),
        decreases ch, g,
    {
        self.lemma_shape();
        self.lemma_did();
        let (ports, n) = (self.p().gives, self.outs().len() as int);
        let r = self.was.request;
        if g > 0 {
            self.lemma_counts(ch, g - 1);
            lemma_goes_on(self.program.wire, self.program.file@, self.all(), ch, n);
            let _ = r.chips@[ch];
            let j = place_on(ports, ch, g - 1);
            lemma_places_rise(ports, ch, g - 1, g - 1);
            if ports[g - 1].chips.contains(ch) {
                assert(has_port(ports, ch, g - 1));
                assert(r.chips@[ch].gives@[j] == goes_back(
                    self.program.wire,
                    self.all(),
                    ch,
                    g - 1,
                ));
                assert(new_before(r, ch, j + 1) == new_before(r, ch, j)
                    + if r.chips@[ch].gives@[j] is New {
                    1int
                } else {
                    0
                });
            }
        } else if ch > 0 {
            self.lemma_counts(ch - 1, n);
            lemma_goes_on(self.program.wire, self.program.file@, self.all(), ch - 1, n);
            let _ = r.chips@[ch - 1];
        }
    }

    /// So each new result has a value of the step's.
    pub(super) proof fn lemma_news_there(self)
        requires
            self.right(),
            self.fits(),
        ensures
            news_there(self.program.wire, self.was.request, self.p().gives, self.fresh()),
    {
        self.lemma_shape();
        assert forall|ch: int, g: int|
            0 <= ch < self.was.request.chips@.len() && #[trigger] has_port(self.p().gives, ch, g)
                && argument_of(self.program.wire, g) is None implies 0 <= new_before(
            self.was.request,
            ch,
            place_on(self.p().gives, ch, g),
        ) < self.fresh().len() by {
            self.lemma_counts(ch, g);
            lemma_counted_pos(self.outs(), self.after.chips, ch, g);
            reveal(news_fit);
            assert(is_new_on(self.outs(), self.after.chips, ch, g));
        }
        reveal(news_there);
    }

    /// **The one new array of a result**, on the chip that has the result: it holds the result's
    /// bytes, and the owner did not have it before.
    pub(super) proof fn lemma_new(self, g: int) -> (ch: int)
        requires
            self.right(),
            self.fits(),
            0 <= g < self.outs().len(),
            self.outs()[g].into is Fresh,
        ensures
            0 <= ch < self.after.chips,
            is_new_on(self.outs(), self.after.chips, ch, g),
            0 <= counted(self.outs(), self.after.chips, ch, g) < self.fresh().len(),
            ({
                let x = self.fresh()[counted(self.outs(), self.after.chips, ch, g)];
                &&& self.news(g) == seq![(ch as usize, x)]
                &&& !self.was.owner.values.contains_key(x)
                &&& self.after.values.contains_key(x) && self.after.values[x] == (ValueView {
                    chip: ch,
                    kind: kind_of(self.outs()[g].array),
                    bytes: Some(self.gives()[g].bytes),
                })
            }),
    {
        self.lemma_shape();
        self.lemma_did();
        let ch = self.lemma_has_chip(g);
        let (gives, mesh) = (self.outs(), self.after.chips);
        assert(is_new_on(gives, mesh, ch, g));
        self.lemma_result(g, ch);
        self.lemma_counts(ch, g);
        lemma_counted_pos(gives, mesh, ch, g);
        assert(counted(gives, mesh, ch, g) < self.fresh().len()) by {
            reveal(news_fit);
        }
        assert forall|c: int| 0 <= c < mesh && #[trigger] is_new_on(gives, mesh, c, g) implies c
            == ch by {
            reveal(one_chip_each);
            assert(self.p().gives[g].chips.contains(c) && self.p().gives[g].chips.contains(ch));
        }
        lemma_new_list(gives, mesh, self.fresh(), g, ch, mesh);
        assert(!self.was.owner.values.contains_key(self.fresh()[counted(gives, mesh, ch, g)])) by {
            reveal(step_done);
        }
        ch
    }

    /// Two results have two new arrays.
    pub(super) proof fn lemma_news_apart(self, g: int, g2: int)
        requires
            self.right(),
            self.fits(),
            0 <= g < g2 < self.outs().len(),
            self.outs()[g].into is Fresh && self.outs()[g2].into is Fresh,
        ensures
            self.news(g)[0].1 != self.news(g2)[0].1,
    {
        self.lemma_did();
        let (ch, ch2) = (self.lemma_new(g), self.lemma_new(g2));
        let (gives, mesh) = (self.outs(), self.after.chips);
        if ch <= ch2 {
            lemma_counted_rise(gives, mesh, ch, g, ch2, g2);
        } else {
            lemma_counted_rise(gives, mesh, ch2, g2, ch, g);
        }
        assert(self.fresh().no_duplicates()) by {
            reveal(step_done);
        }
    }
}

} // verus!
