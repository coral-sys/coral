//! **From the thread that makes a request's items to the task that reads them**: what a token is,
//! what an owner notes, and how a reader's record relates to what was sent. The lists themselves
//! are in [`output_queues`].
//!
//! **The book.** A request's items stand in a *book*: a vstd ghost map from position to item, owned
//! by the sender (the engine's emit). Each push takes the book's new entry for its position. The
//! entry is kept in a persistent form, which never changes and can be copied. The reader gets a
//! copy with what it takes, so it has a lasting record that agrees with what it read. At any later
//! time the holder of the book then knows that what was read is a prefix of what the book says was
//! sent (`lemma_read_prefix`), without a lock and without a runtime check.
//!
//! **The owner.** The caller that opens a list gives its reader a ghost note of whose list it is
//! ([`OfBook`]). The note names the book, and the reader keeps it for good.
//!
//! **Two halves.** What was pushed is kept back until the step's thread lets it out, and a reader
//! sees only what was let out. The producer pushes in the middle of a call, when nothing can be
//! said of what the call did, and lets out after the call, when it can. In place of an item `T` the
//! reader gets a *token* `U` that carries it ([`QueuedItem`]). Only a [`LetsOut`] makes a token of
//! an item, so nothing reaches the reader any other way.
//!
//! **Leaving.** The reader leaves once: it stopped at stop string `k` ([`ReaderState::Stopped`]) or
//! dropped its end ([`ReaderState::Dropped`]). The first leave counts. The engine has no clock: a
//! reader that neither reads nor leaves keeps its request's room. The frontend ends a stalled
//! reader after its own write timeout by dropping it, as for a client that left.
use coral_spec::serving::request::ReqId;
use vstd::prelude::*;
use vstd::resource::map::{GhostMapAuth, GhostPersistentSubmap, GhostPointsTo};
use vstd::resource::Loc;

pub use leave::ReaderState;

pub mod output_queues;

/// How the reader left, in a module of its own: Verus generates accessors for its data variant,
/// which carry no documentation, so the module allows that and holds nothing else.
mod leave {
    #![allow(
        missing_docs,
        reason = "Verus generates undocumented accessors for variants that carry data"
    )]
    use vstd::prelude::*;

    verus! {

/// Whether, and how, the reader left.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ReaderState {
    /// The reader is reading.
    StillReading,
    /// The reader dropped its end.
    Dropped,
    /// The text completed stop string `k`.
    Stopped(u32),
}

} // verus!
}

verus! {

/// Which items end a reader's reading: after it reads one, a receiver reads nothing more.
pub trait EndsReading {
    /// The item is a last one.
    spec fn last(&self) -> bool;

    /// `last`, executable.
    fn is_last(&self) -> (b: bool)
        ensures
            b == self.last(),
    ;
}

/// Whose tokens a queue gives its reader.
pub ghost struct TokenOwner {
    /// The gate that lets them out.
    pub gate: Loc,
    /// The request that they answer.
    pub req: ReqId,
}

/// **What a reader gets in place of an item `T`.**
pub trait QueuedItem<T>: Sized {
    /// The item that it carries.
    spec fn item(&self) -> T;

    /// It is token `n` of those that `of` names.
    spec fn right(&self, of: TokenOwner, n: nat) -> bool;

    /// What a reader keeps of a token that it read.
    type Entry;

    /// `e` is what a reader keeps of token `n` of those that `of` names, when the token carried
    /// `x`.
    spec fn entry_says(e: Self::Entry, of: TokenOwner, n: nat, x: T) -> bool;

    /// What a reader keeps of this token, when it is token `n` of `of`.
    proof fn entry(tracked &self, of: TokenOwner, n: nat) -> (tracked e: Self::Entry)
        requires
            self.right(of, n),
        ensures
            Self::entry_says(e, of, n, self.item()),
    ;

    /// It carries a last item.
    fn ends(&self) -> (b: bool) where T: EndsReading
        ensures
            b == self.item().last(),
    ;
}

/// **Makes tokens of items**, given a `C` that justifies it. What it needs for an item is its own
/// to state (`may`).
pub trait LetsOut<T, U: QueuedItem<T>, C>: Sized {
    /// Whose tokens it makes with `c`.
    spec fn of(&self, c: C) -> TokenOwner;

    /// So far it gave the reader that `c` names exactly `given`.
    spec fn gave(&self, c: C, given: Seq<T>) -> bool;

    /// With `c` it may give every prefix of `sent`.
    spec fn may(&self, c: C, sent: Seq<T>) -> bool;

    /// It is `old`, except for what the reader of `c` was given since.
    spec fn only(&self, old: &Self, c: C) -> bool;

    /// Changing nothing changes nothing for any other reader.
    proof fn lemma_only_same(&self, c: C)
        ensures
            self.only(self, c),
    ;

    /// **Makes the token of `x`**, the item of `sent` that comes after `given`.
    fn open(
        &mut self,
        x: T,
        c: &C,
        first: Ghost<Self>,
        given: Ghost<Seq<T>>,
        sent: Ghost<Seq<T>>,
    ) -> (u: U)
        requires
            old(self).only(&first@, *c) && old(self).gave(*c, given@) && old(self).may(*c, sent@),
            given@.len() < sent@.len() && given@ == sent@.take(given@.len() as int) && x
                == sent@[given@.len() as int],
        ensures
            u.item() == x && u.right(old(self).of(*c), given@.len()),
            final(self).only(&first@, *c) && final(self).gave(*c, given@.push(x))
                && final(self).may(*c, sent@),
            final(self).of(*c) == old(self).of(*c),
    ;
}

/// No number is a last item.
impl EndsReading for u32 {
    open spec fn last(&self) -> bool {
        false
    }

    fn is_last(&self) -> (b: bool) {
        false
    }
}

/// A ghost note of whose queue it is. It names the queue's book.
pub trait OfBook {
    /// The book it names.
    spec fn noted_book_id(&self) -> Loc;

    /// It is the note of a queue that gives the tokens of `of`.
    spec fn gives(&self, of: TokenOwner) -> bool;
}

/// A note of which each queue has exactly one, so two such notes are of two queues.
pub trait OneEach: OfBook {
    /// The type of what the note says.
    type Said;

    /// What the note says.
    spec fn says(&self) -> Self::Said;

    /// Whether `a` and `b` speak of one list and of two entries of it.
    spec fn two_of_one(a: Self::Said, b: Self::Said) -> bool;

    /// Whether `a` and `b` speak of one list.
    spec fn one_list(a: Self::Said, b: Self::Said) -> bool;

    /// Two notes of one list are of two entries. The note is borrowed as mutable for the proof
    /// alone: what it says does not change.
    proof fn apart(tracked &mut self, tracked other: &Self)
        requires
            Self::one_list(old(self).says(), other.says()),
        ensures
            final(self).says() == old(self).says() && final(self).noted_book_id() == old(
                self,
            ).noted_book_id(),
            forall|of: TokenOwner| old(self).gives(of) ==> #[trigger] final(self).gives(of),
            Self::two_of_one(final(self).says(), other.says()),
    ;
}

/// A piece of a book names that book.
impl<T> OfBook for GhostPersistentSubmap<nat, T> {
    closed spec fn noted_book_id(&self) -> Loc {
        self.id()
    }

    /// It says nothing of whose tokens the queue gives.
    open spec fn gives(&self, of: TokenOwner) -> bool {
        true
    }
}

/// Sequence `s` as a map from position to item.
pub closed spec fn as_map<T>(s: Seq<T>) -> Map<nat, T>
    decreases s.len(),
{
    if s.len() == 0 {
        Map::empty()
    } else {
        as_map(s.drop_last()).insert((s.len() - 1) as nat, s.last())
    }
}

/// The map holds exactly the positions of `s`, each with its item.
pub proof fn lemma_as_map_index<T>(s: Seq<T>, i: nat)
    ensures
        as_map(s).contains_key(i) <==> i < s.len(),
        i < s.len() ==> as_map(s)[i] == s[i as int],
    decreases s.len(),
{
    if s.len() > 0 {
        lemma_as_map_index(s.drop_last(), i);
    }
}

/// `known` holds every item of `taken` at its position.
pub closed spec fn covers<T>(known: Map<nat, T>, taken: Seq<T>) -> bool {
    forall|i: int|
        0 <= i < taken.len() ==> #[trigger] known.contains_key(i as nat) && known[i as nat]
            == taken[i]
}

/// One more item adds its position to the map.
pub proof fn lemma_as_map_push<T>(s: Seq<T>, x: T)
    ensures
        as_map(s.push(x)) == as_map(s).insert(s.len(), x),
{
    assert(s.push(x).drop_last() =~= s);
}

/// The map of a sequence holds every item of each of its prefixes.
proof fn lemma_reads_prefix<T>(p: Seq<T>, t: Seq<T>)
    requires
        t.len() <= p.len(),
        t == p.take(t.len() as int),
    ensures
        covers(as_map(p), t),
{
    reveal(covers);
    assert forall|i: int| 0 <= i < t.len() implies #[trigger] as_map(p).contains_key(i as nat)
        && as_map(p)[i as nat] == t[i] by {
        assert(t[i] == p.take(t.len() as int)[i]);
        lemma_as_map_index(p, i as nat);
    }
}

/// **What was read is a prefix of what was sent**, since the record of the reads agrees with the
/// book of everything sent.
pub proof fn lemma_read_prefix<T>(known: Map<nat, T>, taken: Seq<T>, sent: Seq<T>)
    requires
        covers(known, taken),
        known <= as_map(sent),
    ensures
        taken.len() <= sent.len(),
        taken == sent.take(taken.len() as int),
{
    if taken.len() > 0 {
        let k = (taken.len() - 1) as nat;
        assert(known.contains_key(k));
        lemma_as_map_index(sent, k);
    }
    assert forall|i: int| 0 <= i < taken.len() implies taken[i] == sent[i] by {
        assert(known.contains_key(i as nat));
        lemma_as_map_index(sent, i as nat);
    }
    assert(taken =~= sent.take(taken.len() as int));
}

/// `got` has, by its place, what the reader keeps of each token of `of` that it read (`taken`).
#[verifier::opaque]
closed spec fn kept_of<T, U: QueuedItem<T>>(
    got: Map<nat, U::Entry>,
    of: TokenOwner,
    taken: Seq<T>,
) -> bool {
    forall|i: nat|
        i < taken.len() ==> #[trigger] got.contains_key(i) && U::entry_says(
            got[i],
            of,
            i,
            taken[i as int],
        )
}

/// Adds the entry of the next token at its place: the map is then right for what was read before,
/// and also with the next token read.
proof fn lemma_kept_next<T, U: QueuedItem<T>>(
    got: Map<nat, U::Entry>,
    of: TokenOwner,
    taken: Seq<T>,
    x: T,
    e: U::Entry,
)
    requires
        kept_of::<T, U>(got, of, taken),
        U::entry_says(e, of, taken.len(), x),
    ensures
        kept_of::<T, U>(got.insert(taken.len(), e), of, taken),
        kept_of::<T, U>(got.insert(taken.len(), e), of, taken.push(x)),
{
    reveal(kept_of);
    let next = got.insert(taken.len(), e);
    assert forall|i: nat| i < taken.push(x).len() implies #[trigger] next.contains_key(i)
        && U::entry_says(next[i], of, i, taken.push(x)[i as int]) by {
        if i < taken.len() {
            assert(got.contains_key(i));
        }
    }
    assert forall|i: nat| i < taken.len() implies #[trigger] next.contains_key(i) && U::entry_says(
        next[i],
        of,
        i,
        taken[i as int],
    ) by {
        assert(got.contains_key(i));
    }
}

/// **A queue's book**, for an owner that keeps one: the ghost map from position to item, with no
/// runtime size.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "a ghost field, erased by plain cargo"))]
pub struct Book<T> {
    /// The map.
    auth: Tracked<GhostMapAuth<nat, T>>,
}

impl<T> Book<T> {
    /// The book's name.
    pub closed spec fn id(&self) -> Loc {
        self.auth@.id()
    }

    /// What it holds: position to item.
    pub closed spec fn view(&self) -> Map<nat, T> {
        self.auth@@
    }

    /// A new, empty book, and the empty piece a queue starts from.
    pub fn new() -> (r: (Book<T>, Tracked<GhostPersistentSubmap<nat, T>>))
        ensures
            r.0.view() == Map::<nat, T>::empty(),
            r.1@.id() == r.0.id(),
            r.1@@ == Map::<nat, T>::empty(),
    {
        let tracked (auth, empty) = GhostMapAuth::<nat, T>::new(Map::empty());
        let tracked piece = empty.persist();
        (Book { auth: Tracked(auth) }, Tracked(piece))
    }

    /// A piece that names the book and holds nothing: the note for a queue whose owner has nothing
    /// more to say.
    pub fn empty_piece(&self) -> (n: Tracked<GhostPersistentSubmap<nat, T>>)
        ensures
            n@.noted_book_id() == self.id(),
    {
        Tracked(self.auth.borrow().empty().persist())
    }

    /// The whole map, for the owner to let items out by. No runtime effect.
    pub fn whole(&self) -> (a: Tracked<&GhostMapAuth<nat, T>>)
        ensures
            a@.id() == self.id() && a@@ == self.view(),
    {
        Tracked(self.auth.borrow())
    }

    /// The entry for item `x` at position `k`, where the book has none so far.
    pub fn mark(&mut self, k: Ghost<nat>, x: Ghost<T>) -> (m: Tracked<GhostPointsTo<nat, T>>)
        requires
            !old(self).view().contains_key(k@),
        ensures
            final(self).id() == old(self).id(),
            final(self).view() == old(self).view().insert(k@, x@),
            m@.id() == old(self).id(),
            m@.key() == k@,
            m@.value() == x@,
    {
        let tracked m = self.auth.borrow_mut().insert(k@, x@);
        Tracked(m)
    }

    /// Takes back entry `m`, which a push refused.
    pub fn unmark(&mut self, m: Tracked<GhostPointsTo<nat, T>>)
        requires
            m@.id() == old(self).id(),
        ensures
            final(self).id() == old(self).id(),
            final(self).view() == old(self).view().remove(m@.key()),
    {
        proof {
            self.auth.borrow_mut().delete_points_to(m.get());
        }
    }
}

/// `words` are the tokens of `of` from token `n` on, and carry `items`.
pub closed spec fn carry<T, U: QueuedItem<T>>(
    words: Seq<U>,
    of: TokenOwner,
    n: nat,
    items: Seq<T>,
) -> bool {
    words.len() == items.len() && forall|i: int|
        0 <= i < words.len() ==> (#[trigger] words[i]).item() == items[i] && words[i].right(
            of,
            (n + i) as nat,
        )
}

} // verus!
