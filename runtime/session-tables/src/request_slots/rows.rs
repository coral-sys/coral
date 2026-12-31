//! **The list of the request slots** ([`RequestSlotTable`]). Each request that is served has one
//! entry of 64 bytes with all numbers that a step reads of it. Apart from it are the tokens that
//! the request took in and was given, and what the server's rule keeps of it (`S`): its state, its
//! stop tokens and its settings, of any number. This file knows no stop token and no setting. The
//! list is allocated at verified startup and does not grow.
//!
//! `slot_entry_right` says what the numbers of a live entry mean: its cursor stands after its
//! steps, its tokens are its prompt and then each token that was judged good, and the next one that
//! it takes in is the token at the place of its next step. Any number of its steps may be in
//! flight: their tokens come later, the oldest first, and there are never more of them than the
//! request may still be given tokens. A move changes one entry and says that all others are as they
//! were.
#[cfg(verus_keep_ghost)]
use super::cursor::at;
use super::cursor::Cursor;
#[cfg(verus_keep_ghost)]
use super::order::{
    closed_up, lemma_comes, lemma_freed, lemma_leaves, lemma_none, lemma_placed, lemma_swapped,
    request_slots_closed_up, request_slots_swapped, swapped,
};
#[cfg(verus_keep_ghost)]
use super::order::{placed, RequestSlotPlacement};
use vstd::prelude::*;

verus! {

/// **What a rule's links say of the steps of its requests.** A rule of tokens has `first` and
/// `words` and not `apart`: each output is one token, and the next step takes it in. A rule that
/// fills a block over a few rounds has `apart` alone: a round takes no token in, and follows both
/// the round before it and the last step of its prompt.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct StepForm {
    /// The step that takes in the last token of the prompt gives an output.
    pub first: bool,
    /// An output is one token, and the next step takes it in.
    pub words: bool,
    /// A step after the prompt follows the prompt's last step on an edge of its own, beside the
    /// step before it.
    pub apart: bool,
}

/// How many outputs the steps of the entry `r` give so far, those in flight included.
// verus-lint: allow(no-new-open-spec): one number of a row, which the contracts of the request slots are written in
pub open spec fn made(r: RequestSlotEntry, first: bool) -> int {
    if r.old < r.prompt {
        0
    } else {
        r.old - r.prompt + if first {
            1int
        } else {
            0
        }
    }
}

/// The numbers that a step reads of a request, in one cache line.
#[derive(Clone, Copy)]
#[repr(align(64))]
pub struct RequestSlotEntry {
    /// The last token that it was given.
    pub last_token: u32,
    /// Its steps so far, those in flight included. In its prompt each took in one token. After the
    /// prompt this is a count of steps and not a place in the text, since a round takes no token
    /// in.
    pub old: u32,
    /// The tokens of its prompt.
    pub prompt: u32,
    /// The outputs that it may still be given, those of its steps in flight included. An output is
    /// a token or a whole block.
    pub left: u32,
    /// The outputs that it was given.
    pub got: u32,
    /// Where its next step writes.
    pub at: Cursor,
    /// Its batch index in the record.
    pub place: u16,
    /// A request has the request slot, and is in the record.
    pub live: bool,
    /// Its rule said that it ends: no further step of it goes out.
    pub over: bool,
    /// Its last tokens that are not in its list yet, the first `held` of these: tokens go to the
    /// list four at a time. No other file reads this field, `held` or `len`.
    pub last: [u32; 3],
    /// See `last`.
    pub held: u8,
    /// How many tokens it has, so that no step has to look at the list for it.
    pub len: u32,
}

impl RequestSlotEntry {
    /// The entry as the statements speak of it: without where its last tokens lie and how many
    /// tokens it has, which its text says.
    pub closed spec fn plain(self) -> RequestSlotEntry {
        RequestSlotEntry { last: arbitrary(), held: 0, len: 0, ..self }
    }
}

/// What the rule says about a token that a request was given.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum RuleVerdict {
    /// The request goes on.
    Goes,
    /// The token is the request's last.
    Ends,
    /// The rule cannot use the token. Nothing of it is kept, and the request ends.
    Fault,
}

/// **The numbers of a live entry mean what they say.** `text`: its prompt, then each token that was
/// judged good.
#[verifier::opaque]
pub open spec fn slot_entry_right(
    r: RequestSlotEntry,
    text: Seq<u32>,
    cells: u16,
    vocab: u32,
    form: StepForm,
) -> bool {
    &&& at(r.at, cells as nat, r.old as nat)
    &&& 0 < r.prompt <= text.len() && r.prompt + r.got + r.left
        < u32::MAX
    // A request that may be given no more outputs is over.
    &&& r.left == 0
        ==> r.over
    // No output was judged that no step gave, and no more are to come than the request may be
    // given. A request that is over takes none of those that still come.
    &&& r.got <= made(r, form.first)
    &&& !r.over ==> made(r, form.first) <= r.got
        + r.left
    // The text grows by tokens alone, and the next step takes in the last one.
    &&& text.len() == r.prompt + if form.words {
        r.got as int
    } else {
        0
    }
    &&& form.words && r.old >= r.prompt && r.got == made(r, form.first) ==> r.last_token
        == text[r.old as int]
    &&& forall|i: int| r.prompt <= i < text.len() ==> #[trigger] text[i] < vocab
}

/// The entry `r` after one more output, which leaves the request `over` or not. Only a rule of
/// tokens says which token that was.
// verus-lint: allow(no-new-open-spec): what a move of one request slot gives
pub open spec fn entry_given_output(
    r: RequestSlotEntry,
    form: StepForm,
    token_id: u32,
    over: bool,
) -> RequestSlotEntry {
    RequestSlotEntry {
        last_token: if form.words {
            token_id
        } else {
            r.last_token
        },
        left: (r.left - 1) as u32,
        got: (r.got + 1) as u32,
        over,
        ..r
    }
}

/// The tokens of a request slot's request: its prompt, then each token that it was given.
/// The last ones, at most three, are in `RequestSlotEntry::last`.
struct RequestTokens {
    token_ids: Vec<u32>,
}

/// `b` is `a` at another batch index of the record, or out of the record.
#[verifier::opaque]
spec fn only_moved(a: RequestSlotEntry, b: RequestSlotEntry) -> bool {
    b == (RequestSlotEntry { place: b.place, live: b.live, ..a }) && (b.live ==> a.live)
}

/// All tokens of a request slot's request: those on the list, then those in its entry.
closed spec fn all_token_ids(r: RequestSlotEntry, t: RequestTokens) -> Seq<u32> {
    t.token_ids@ + r.last@.take(r.held as int)
}

/// The list has the whole prompt, and all tokens up to the last place that divides by four, and the
/// entry says how many tokens there are.
closed spec fn held_right(r: RequestSlotEntry, t: RequestTokens) -> bool {
    r.prompt <= t.token_ids@.len() && held_few(r, t) && r.len == t.token_ids@.len() + r.held
}

/// The entry holds only tokens after the last place that divides by four.
closed spec fn held_few(r: RequestSlotEntry, t: RequestTokens) -> bool {
    r.held <= 3 && r.held as int <= (t.token_ids@.len() + r.held) % 4
}

/// The entry of a request slot stays right when it is given `token_id`, the oldest token that was
/// still to come.
proof fn lemma_right_given(
    a: RequestSlotEntry,
    b: RequestSlotEntry,
    text: Seq<u32>,
    token_id: u32,
    sizes: (u16, u32),
    form: StepForm,
)
    requires
        slot_entry_right(a, text, sizes.0, sizes.1, form) && form.first && form.words && a.got
            < made(a, form.first) && token_id < sizes.1 && a.left > 0 && !a.over,
        b.at == a.at && b.old == a.old && b.prompt == a.prompt && b.last_token == token_id && b.left
            == a.left - 1 && b.got == a.got + 1,
        b.left == 0 ==> b.over,
    ensures
        slot_entry_right(b, text.push(token_id), sizes.0, sizes.1, form),
{
    reveal(slot_entry_right);
}

/// The tokens of a request that was given `token_id`: it went to the list, with none in the entry,
/// or into the entry.
proof fn lemma_token_given(
    a: (RequestSlotEntry, RequestTokens),
    b: (RequestSlotEntry, RequestTokens),
    token_id: u32,
)
    requires
        held_right(a.0, a.1) && b.0.prompt == a.0.prompt && b.0.len == a.0.len + 1,
        a.0.held == 0 && b.0.held == 0 && b.1.token_ids@ == a.1.token_ids@.push(token_id) || {
            &&& a.0.held < 3 && b.0.held == a.0.held + 1 && b.1.token_ids@ == a.1.token_ids@
                && b.0.last@ == a.0.last@.update(a.0.held as int, token_id)
            &&& all_token_ids(a.0, a.1).len() % 4 != 3
        },
    ensures
        all_token_ids(b.0, b.1) == all_token_ids(a.0, a.1).push(token_id) && held_right(b.0, b.1),
{
    assert(all_token_ids(b.0, b.1) =~= all_token_ids(a.0, a.1).push(token_id));
}

/// The request slots, in a list that stays as long as the server runs.
pub struct RequestSlotTable<S> {
    entries: Vec<RequestSlotEntry>,
    /// The tokens of each request slot's request.
    tokens_by_slot: Vec<RequestTokens>,
    /// What the rule keeps of each request slot's request.
    own: Vec<Option<S>>,
    /// The request slot at each batch index of the record.
    order: Vec<u16>,
    /// The request slots that no request has.
    free: Vec<u16>,
    /// How many cells a page has.
    cells_per_page: u16,
    /// The size of the vocabulary: each token ID is below it.
    vocab: u32,
    /// How the steps of each request follow each other.
    form: StepForm,
}

/// What the order reads of the entries.
pub closed spec fn request_slot_placements(slot_entries: Seq<RequestSlotEntry>) -> Seq<
    RequestSlotPlacement,
> {
    Seq::new(
        slot_entries.len(),
        |s: int|
            RequestSlotPlacement {
                live: slot_entries[s].live,
                place: slot_entries[s].place as int,
            },
    )
}

impl<S> RequestSlotTable<S> {
    /// `request_slots` request slots that nobody has, each with room for the tokens of a request of
    /// `most` tokens, on pages of `cells` cells.
    pub fn new(request_slots: u16, cells: u16, vocab: u32, most: usize, form: StepForm) -> (r:
        RequestSlotTable<S>)
        requires
            cells > 0 && form.first == form.words,
        ensures
            r.inv(),
            r.request_slots() == request_slots && r.sizes() == (cells, vocab) && r.form() == form
                && r.order().len() == 0 && r.free().len() == request_slots,
    {
        let n = request_slots as usize;
        let mut slot_entries: Vec<RequestSlotEntry> = Vec::with_capacity(n);
        let mut text: Vec<RequestTokens> = Vec::with_capacity(n);
        let mut own: Vec<Option<S>> = Vec::with_capacity(n);
        let mut free: Vec<u16> = Vec::with_capacity(n);
        let mut i: u16 = 0;
        while i < request_slots
            invariant
                i <= request_slots,
                slot_entries@.len() == i && text@.len() == i && own@.len() == i && free@.len() == i,
                forall|x: int|
                    0 <= x < i ==> !(#[trigger] slot_entries@[x]).live && slot_entries@[x].held
                        == 0,
                forall|x: int| 0 <= x < i ==> #[trigger] free@[x] == x,
            decreases request_slots - i,
        {
            let at = Cursor { page: 0, cell: 0 };
            slot_entries.push(
                RequestSlotEntry {
                    last_token: 0,
                    old: 0,
                    prompt: 0,
                    left: 0,
                    got: 0,
                    at,
                    place: 0,
                    live: false,
                    over: false,
                    last: [0;3],
                    held: 0,
                    len: 0,
                },
            );
            text.push(RequestTokens { token_ids: Vec::with_capacity(most) });
            own.push(None);
            free.push(i);
            i += 1;
        }
        proof {
            assert(free@.no_duplicates());
            lemma_none(request_slot_placements(slot_entries@), free@);
        }
        RequestSlotTable {
            entries: slot_entries,
            tokens_by_slot: text,
            own,
            order: Vec::with_capacity(n),
            free,
            cells_per_page: cells,
            vocab,
            form,
        }
    }

    /// How many request slots there are.
    pub closed spec fn request_slots(&self) -> nat {
        self.entries@.len()
    }

    /// The entry of request slot `s`, but for where its last tokens lie.
    pub closed spec fn row(&self, s: int) -> RequestSlotEntry {
        self.entries@[s].plain()
    }

    /// The tokens of the request in slot `s` that are on its list, without those still in its
    /// entry.
    pub closed spec fn listed(&self, s: int) -> Seq<u32> {
        self.tokens_by_slot@[s].token_ids@
    }

    /// The tokens of the request in slot `s`.
    pub closed spec fn tokens_of_slot(&self, s: int) -> Seq<u32> {
        all_token_ids(self.entries@[s], self.tokens_by_slot@[s])
    }

    /// What the rule keeps of each request slot's request. `None`: the request slot has had no
    /// request yet.
    pub closed spec fn owns(&self) -> Seq<Option<S>> {
        self.own@
    }

    /// The request slot at each batch index of the record.
    pub closed spec fn order(&self) -> Seq<u16> {
        self.order@
    }

    /// The request slots that no request has.
    pub closed spec fn free(&self) -> Seq<u16> {
        self.free@
    }

    /// The cells of a page, and the size of the vocabulary: every token that a request is given is
    /// below it.
    pub closed spec fn sizes(&self) -> (u16, u32) {
        (self.cells_per_page, self.vocab)
    }

    /// How the steps of each request follow each other.
    pub closed spec fn form(&self) -> StepForm {
        self.form
    }

    /// `RequestSlotTable::form`.
    pub fn step_form(&self) -> (f: StepForm)
        ensures
            f == self.form(),
    {
        self.form
    }

    /// Batch indices and request slots name each other, and what each live entry says is so.
    pub closed spec fn inv(&self) -> bool {
        &&& self.entries@.len() == self.tokens_by_slot@.len() && self.entries@.len()
            == self.own@.len() && self.entries@.len() <= 0xffff
        &&& self.cells_per_page > 0 && self.form.first == self.form.words
        &&& placed(request_slot_placements(self.entries@), self.order@, self.free@)
        &&& forall|s: int|
            0 <= s < self.entries@.len() && (#[trigger] self.entries@[s]).live ==> slot_entry_right(
                self.entries@[s],
                self.tokens_of_slot(s),
                self.cells_per_page,
                self.vocab,
                self.form,
            ) && held_right(self.entries@[s], self.tokens_by_slot@[s]) && self.own@[s] is Some
        &&& forall|s: int|
            0 <= s < self.entries@.len() ==> held_few(
                #[trigger] self.entries@[s],
                self.tokens_by_slot@[s],
            )
    }

    /// Every request slot but `s` is as it was: what a change of one request slot leaves alone.
    #[verifier::opaque]
    pub open spec fn but(&self, old: RequestSlotTable<S>, s: int) -> bool {
        &&& self.request_slots() == old.request_slots() && self.sizes() == old.sizes()
            && self.form() == old.form()
        &&& forall|x: int|
            0 <= x < self.request_slots() && x != s ==> #[trigger] self.row(x) == old.row(x)
                && self.tokens_of_slot(x) == old.tokens_of_slot(x)
    }

    /// **What the invariant says of one live request slot.**
    pub proof fn lemma_live(&self, s: int)
        requires
            self.inv(),
            0 <= s < self.request_slots(),
            self.row(s).live,
        ensures
            slot_entry_right(
                self.row(s),
                self.tokens_of_slot(s),
                self.sizes().0,
                self.sizes().1,
                self.form(),
            ),
            self.row(s).place < self.order().len() && self.order()[self.row(s).place as int] == s,
            s < self.owns().len() && self.owns()[s] is Some,
            self.form().first == self.form().words,
    {
        reveal(slot_entry_right);
        lemma_placed(request_slot_placements(self.entries@), self.order@, self.free@);
        assert(request_slot_placements(self.entries@)[s].live);
        assert(self.entries@[s].live);
    }

    /// **What the order holds**: only live request slots, each at the batch index that its entry
    /// says.
    pub proof fn lemma_order(&self)
        requires
            self.inv(),
        ensures
            forall|p: int|
                0 <= p < self.order().len() ==> (#[trigger] self.order()[p]) < self.request_slots()
                    && self.row(self.order()[p] as int).live && self.row(
                    self.order()[p] as int,
                ).place == p,
            forall|s: int|
                0 <= s < self.request_slots() && (#[trigger] self.row(s)).live ==> self.row(s).place
                    < self.order().len() && self.order()[self.row(s).place as int] == s,
            forall|i: int|
                0 <= i < self.free().len() ==> (#[trigger] self.free()[i]) < self.request_slots()
                    && !self.row(self.free()[i] as int).live,
            self.free().no_duplicates() && self.request_slots() <= 0xffff,
    {
        reveal(placed);
        assert forall|p: int| 0 <= p < self.order().len() implies (#[trigger] self.order()[p])
            < self.request_slots() && self.row(self.order()[p] as int).live && self.row(
            self.order()[p] as int,
        ).place == p by {
            assert(request_slot_placements(self.entries@)[self.order@[p] as int].live);
        }
        assert forall|s: int|
            0 <= s < self.request_slots() && (#[trigger] self.row(s)).live implies self.row(s).place
            < self.order().len() && self.order()[self.row(s).place as int] == s by {
            assert(request_slot_placements(self.entries@)[s].live);
        }
        assert forall|i: int| 0 <= i < self.free().len() implies (#[trigger] self.free()[i])
            < self.request_slots() && !self.row(self.free()[i] as int).live by {
            assert(!request_slot_placements(self.entries@)[self.free@[i] as int].live);
        }
    }

    /// **Entries that only changed their batch index, or left the record, say the same of their
    /// requests.**
    proof fn lemma_same_requests(&self, was: Self)
        requires
            was.inv() && self.entries@.len() == was.entries@.len(),
            self.tokens_by_slot@ == was.tokens_by_slot@ && self.own@ == was.own@
                && self.cells_per_page == was.cells_per_page && self.vocab == was.vocab && self.form
                == was.form,
            forall|x: int|
                0 <= x < was.entries@.len() ==> only_moved(
                    was.entries@[x],
                    #[trigger] self.entries@[x],
                ),
        ensures
            forall|x: int|
                0 <= x < was.entries@.len() ==> #[trigger] self.tokens_of_slot(x)
                    == was.tokens_of_slot(x),
            forall|x: int|
                0 <= x < self.entries@.len() && (#[trigger] self.entries@[x]).live
                    ==> slot_entry_right(
                    self.entries@[x],
                    self.tokens_of_slot(x),
                    self.cells_per_page,
                    self.vocab,
                    self.form,
                ) && held_right(self.entries@[x], self.tokens_by_slot@[x]) && self.own@[x] is Some,
    {
        reveal(only_moved);
        assert forall|x: int| 0 <= x < was.entries@.len() implies #[trigger] self.tokens_of_slot(x)
            == was.tokens_of_slot(x) by {
            assert(only_moved(was.entries@[x], self.entries@[x]));
        }
        assert forall|x: int|
            0 <= x < self.entries@.len() && (
            #[trigger] self.entries@[x]).live implies slot_entry_right(
            self.entries@[x],
            self.tokens_of_slot(x),
            self.cells_per_page,
            self.vocab,
            self.form,
        ) && held_right(self.entries@[x], self.tokens_by_slot@[x]) && self.own@[x] is Some by {
            assert(only_moved(was.entries@[x], self.entries@[x]));
            assert(was.entries@[x].live && self.tokens_of_slot(x) == was.tokens_of_slot(x));
            reveal(slot_entry_right);
        }
    }

    /// Where the tokens of a live request slot lie.
    proof fn lemma_held(&self, s: int)
        requires
            self.inv(),
            0 <= s < self.request_slots(),
            self.row(s).live,
        ensures
            held_right(self.entries@[s], self.tokens_by_slot@[s]) && self.tokens_by_slot@.len()
                == self.request_slots(),
    {
        assert(self.entries@[s].live);
    }

    /// How many batched requests the next record has.
    pub fn live(&self) -> (n: usize)
        ensures
            n == self.order().len(),
    {
        self.order.len()
    }

    /// The request slot at each batch index of the next record.
    pub fn request_slots_in_order(&self) -> (o: &[u16])
        ensures
            o@ == self.order(),
    {
        self.order.as_slice()
    }

    /// The request slot at batch index `p`.
    pub fn request_slot(&self, p: usize) -> (s: u16)
        requires
            self.inv(),
            p < self.order().len(),
        ensures
            s == self.order()[p as int] && s < self.request_slots() && self.row(s as int).live
                && self.row(s as int).place == p,
    {
        proof {
            lemma_placed(request_slot_placements(self.entries@), self.order@, self.free@);
        }
        self.order[p]
    }

    /// The whole entry of request slot `s`.
    pub fn request_slot_entry(&self, s: u16) -> (r: &RequestSlotEntry)
        requires
            s < self.request_slots(),
        ensures
            r.plain() == self.row(s as int),
            self.row(s as int) matches x && r.last_token == x.last_token && r.old == x.old
                && r.prompt == x.prompt && r.left == x.left && r.got == x.got && r.at == x.at
                && r.place == x.place && r.live == x.live && r.over == x.over,
    {
        &self.entries[s as usize]
    }

    /// The size of the vocabulary: each token that a request is given is below it.
    pub fn below(&self) -> (n: u32)
        ensures
            n == self.sizes().1,
    {
        self.vocab
    }

    /// How many tokens the request in slot `s` has: its prompt, and those that it was given.
    pub fn token_count(&self, s: u16) -> (n: u32)
        requires
            self.inv(),
            s < self.request_slots() && self.row(s as int).live,
        ensures
            n == self.tokens_of_slot(s as int).len(),
    {
        proof {
            self.lemma_live(s as int);
            self.lemma_held(s as int);
        }
        self.entries[s as usize].len
    }

    /// How many outputs the steps of the request in slot `s` give so far (`made`).
    pub fn made(&self, s: u16) -> (n: u32)
        requires
            self.inv(),
            s < self.request_slots() && self.row(s as int).live,
        ensures
            n == made(self.row(s as int), self.form().first),
    {
        proof {
            self.lemma_live(s as int);
            reveal(slot_entry_right);
        }
        let r = &self.entries[s as usize];
        if r.old < r.prompt {
            0
        } else if self.form.first {
            r.old - r.prompt + 1
        } else {
            r.old - r.prompt
        }
    }

    /// What the rule keeps of the request in slot `s`: there is something while the request slot is
    /// live.
    pub fn own(&self, s: u16) -> (x: Option<&S>)
        requires
            self.inv(),
            s < self.request_slots(),
        ensures
            x is Some == self.owns()[s as int] is Some,
            x matches Some(y) ==> Some(*y) == self.owns()[s as int],
            self.row(s as int).live ==> x is Some,
    {
        self.own[s as usize].as_ref()
    }

    /// Swaps what the rule keeps of the request in slot `s` with `other`: a rule that changes its
    /// state takes it out this way, and puts it back.
    pub fn swap_own(&mut self, s: u16, other: &mut Option<S>)
        requires
            old(self).inv(),
            s < old(self).request_slots() && (old(self).row(s as int).live ==> *old(other) is Some),
        ensures
            final(self).inv(),
            final(self).owns() == old(self).owns().update(s as int, *old(other)) && *final(other)
                == old(self).owns()[s as int],
            final(self).order() == old(self).order() && final(self).free() == old(self).free(),
            final(self).request_slots() == old(self).request_slots() && final(self).sizes() == old(
                self,
            ).sizes() && final(self).form() == old(self).form(),
            forall|x: int|
                0 <= x < old(self).request_slots() ==> #[trigger] final(self).row(x) == old(
                    self,
                ).row(x) && final(self).tokens_of_slot(x) == old(self).tokens_of_slot(x),
    {
        let ghost was = *self;
        core::mem::swap(&mut self.own[s as usize], other);
        assert(self.own@ =~= was.own@.update(s as int, *old(other)));
    }

    /// **The prompt tokens that the next `n` steps of request slot `s` take in.**
    pub fn piece(&self, s: u16, n: u32) -> (w: &[u32])
        requires
            self.inv(),
            s < self.request_slots() && self.row(s as int).live && !self.row(s as int).over,
            self.row(s as int).old + n <= self.row(s as int).prompt,
        ensures
            w@ == self.tokens_of_slot(s as int).subrange(
                self.row(s as int).old as int,
                self.row(s as int).old + n,
            ),
    {
        proof {
            self.lemma_live(s as int);
            self.lemma_held(s as int);
        }
        let old = self.entries[s as usize].old;
        let t = &self.tokens_by_slot[s as usize];
        let w = vstd::slice::slice_subrange(
            t.token_ids.as_slice(),
            old as usize,
            (old + n) as usize,
        );
        assert(w@ =~= self.tokens_of_slot(s as int).subrange(old as int, old + n));
        w
    }

    /// **The token that the next step of request slot `s` takes in after the prompt**: the one that
    /// it was given last.
    pub fn last_given_token_id(&self, s: u16) -> (w: u32)
        requires
            self.inv(),
            s < self.request_slots() && self.row(s as int).live && !self.row(s as int).over,
            self.row(s as int).prompt <= self.row(s as int).old < self.tokens_of_slot(
                s as int,
            ).len(),
        ensures
            w == self.tokens_of_slot(s as int)[self.row(s as int).old as int],
    {
        proof {
            self.lemma_live(s as int);
            reveal(slot_entry_right);
        }
        self.entries[s as usize].last_token
    }

    /// The tokens of request slot `s`'s request, except for at most the last three
    /// ([`RequestSlotTable::settle`] brings them). This also works for a request that is over, or
    /// that left while its request slot has not been given to another.
    pub fn list(&self, s: u16) -> (w: &[u32])
        requires
            self.inv(),
            s < self.request_slots(),
        ensures
            w@.is_prefix_of(self.tokens_of_slot(s as int)) && self.tokens_of_slot(s as int).len()
                <= w@.len() + 3,
            w@ == self.listed(s as int) && self.tokens_of_slot(s as int).len() / 4 * 4 <= w@.len(),
    {
        assert(held_few(self.entries@[s as int], self.tokens_by_slot@[s as int]));
        self.tokens_by_slot[s as usize].token_ids.as_slice()
    }

    /// Moves the last tokens of request slot `s`'s request to its list, so that the list has them
    /// all.
    pub fn settle(&mut self, s: u16)
        requires
            old(self).inv(),
            s < old(self).request_slots() && old(self).row(s as int).live,
        ensures
            final(self).inv(),
            final(self).but(*old(self), s as int) && final(self).order() == old(self).order()
                && final(self).free() == old(self).free(),
            final(self).tokens_of_slot(s as int) == old(self).tokens_of_slot(s as int)
                && final(self).owns() == old(self).owns(),
            final(self).row(s as int) == old(self).row(s as int),
            final(self).listed(s as int) == old(self).tokens_of_slot(s as int),
    {
        self.bring(s);
    }

    /// [`RequestSlotTable::settle`], which also says that the entry holds none afterwards.
    fn bring(&mut self, s: u16)
        requires
            old(self).inv(),
            s < old(self).request_slots() && old(self).row(s as int).live,
        ensures
            final(self).inv(),
            final(self).but(*old(self), s as int) && final(self).order@ == old(self).order@
                && final(self).free@ == old(self).free@,
            final(self).tokens_of_slot(s as int) == old(self).tokens_of_slot(s as int)
                && final(self).own@ == old(self).own@,
            final(self).entries@ == old(self).entries@.update(
                s as int,
                RequestSlotEntry { held: 0, ..old(self).entries@[s as int] },
            ),
            final(self).tokens_by_slot@[s as int].token_ids@ == old(self).tokens_of_slot(s as int),
    {
        let ghost was = *self;
        let i = s as usize;
        proof {
            self.lemma_live(s as int);
            self.lemma_held(s as int);
        }
        let (n, last) = (self.entries[i].held, self.entries[i].last);
        let mut k: u8 = 0;
        while k < n
            invariant
                k <= n <= 3 && n == was.entries@[i as int].held && last
                    == was.entries@[i as int].last,
                i < was.tokens_by_slot@.len() && self.tokens_by_slot@.len()
                    == was.tokens_by_slot@.len(),
                self.entries == was.entries && self.own == was.own && self.order == was.order
                    && self.free == was.free && self.cells_per_page == was.cells_per_page
                    && self.vocab == was.vocab && self.form == was.form,
                self.tokens_by_slot@[i as int].token_ids@
                    == was.tokens_by_slot@[i as int].token_ids@ + last@.take(k as int),
                forall|x: int|
                    0 <= x < was.tokens_by_slot@.len() && x != i
                        ==> #[trigger] self.tokens_by_slot@[x] == was.tokens_by_slot@[x],
            decreases n - k,
        {
            self.tokens_by_slot[i].token_ids.push(last[k as usize]);
            assert(self.tokens_by_slot@[i as int].token_ids@
                =~= was.tokens_by_slot@[i as int].token_ids@ + last@.take(k + 1));
            k += 1;
        }
        self.entries[i].held = 0;
        proof {
            assert(self.tokens_of_slot(s as int) =~= was.tokens_of_slot(s as int));
            assert(slot_entry_right(
                self.entries@[s as int],
                self.tokens_of_slot(s as int),
                self.cells_per_page,
                self.vocab,
                self.form,
            )) by {
                reveal(slot_entry_right);
            }
            assert(request_slot_placements(self.entries@) =~= request_slot_placements(
                was.entries@,
            ));
            assert(self.but(was, s as int)) by {
                reveal(RequestSlotTable::but);
            }
        }
    }

    /// Notes that `n` steps of request slot `s` went out, whose tokens are all known. Its cursor
    /// stands after them. Returns how many pages became full.
    pub fn note_launched_steps(&mut self, s: u16, n: u32) -> (full: u32)
        requires
            old(self).inv(),
            s < old(self).request_slots() && old(self).row(s as int).live && !old(self).row(
                s as int,
            ).over,
            old(self).row(s as int).old + n <= old(self).tokens_of_slot(s as int).len(),
        ensures
            final(self).inv(),
            final(self).but(*old(self), s as int) && final(self).order() == old(self).order()
                && final(self).free() == old(self).free(),
            final(self).tokens_of_slot(s as int) == old(self).tokens_of_slot(s as int)
                && final(self).owns() == old(self).owns(),
            final(self).row(s as int) == (RequestSlotEntry {
                old: (old(self).row(s as int).old + n) as u32,
                at: final(self).row(s as int).at,
                ..old(self).row(s as int)
            }),
            final(self).row(s as int).at.page == old(self).row(s as int).at.page + full,
    {
        self.stepped(s, n)
    }

    /// **Notes that one step of request slot `s` went out whose token only the GPU has**: the step
    /// before it is in flight too. No more steps go out than the request may still be given tokens,
    /// so none runs after its limit.
    pub fn went_ahead(&mut self, s: u16) -> (full: u32)
        requires
            old(self).inv(),
            s < old(self).request_slots() && old(self).row(s as int).live && !old(self).row(
                s as int,
            ).over,
            old(self).form().words,
            old(self).row(s as int).prompt <= old(self).row(s as int).old && old(
                self,
            ).tokens_of_slot(s as int).len() <= old(self).row(s as int).old,
            old(self).row(s as int).old + 1 < old(self).tokens_of_slot(s as int).len() + old(
                self,
            ).row(s as int).left,
        ensures
            final(self).inv(),
            final(self).but(*old(self), s as int) && final(self).order() == old(self).order()
                && final(self).free() == old(self).free(),
            final(self).tokens_of_slot(s as int) == old(self).tokens_of_slot(s as int)
                && final(self).owns() == old(self).owns(),
            final(self).row(s as int) == (RequestSlotEntry {
                old: (old(self).row(s as int).old + 1) as u32,
                at: final(self).row(s as int).at,
                ..old(self).row(s as int)
            }),
            final(self).row(s as int).at.page == old(self).row(s as int).at.page + full,
    {
        self.stepped(s, 1)
    }

    /// **One round of request slot `s` went out**, which takes no token in. The output of the round
    /// before was judged, so a request has one round in flight at a time.
    pub fn went_round(&mut self, s: u16) -> (full: u32)
        requires
            old(self).inv(),
            s < old(self).request_slots() && old(self).row(s as int).live && !old(self).row(
                s as int,
            ).over,
            !old(self).form().words && old(self).row(s as int).old >= old(self).row(
                s as int,
            ).prompt,
            old(self).row(s as int).got == made(old(self).row(s as int), old(self).form().first)
                && old(self).row(s as int).left > 0,
        ensures
            final(self).inv(),
            final(self).but(*old(self), s as int) && final(self).order() == old(self).order()
                && final(self).free() == old(self).free(),
            final(self).tokens_of_slot(s as int) == old(self).tokens_of_slot(s as int)
                && final(self).owns() == old(self).owns(),
            final(self).row(s as int) == (RequestSlotEntry {
                old: (old(self).row(s as int).old + 1) as u32,
                at: final(self).row(s as int).at,
                ..old(self).row(s as int)
            }),
            final(self).row(s as int).at.page == old(self).row(s as int).at.page + full,
    {
        self.stepped(s, 1)
    }

    /// What [`RequestSlotTable::note_launched_steps`], [`RequestSlotTable::went_ahead`] and
    /// [`RequestSlotTable::went_round`] have in common.
    fn stepped(&mut self, s: u16, n: u32) -> (full: u32)
        requires
            old(self).inv(),
            s < old(self).request_slots() && old(self).row(s as int).live && !old(self).row(
                s as int,
            ).over,
            old(self).row(s as int).old + n <= old(self).tokens_of_slot(s as int).len() || {
                &&& n == 1 && old(self).form().words && old(self).row(s as int).prompt <= old(
                    self,
                ).row(s as int).old && old(self).tokens_of_slot(s as int).len() <= old(self).row(
                    s as int,
                ).old
                &&& old(self).row(s as int).old + 1 < old(self).tokens_of_slot(s as int).len()
                    + old(self).row(s as int).left
            } || {
                &&& n == 1 && !old(self).form().words && old(self).row(s as int).old >= old(
                    self,
                ).row(s as int).prompt
                &&& old(self).row(s as int).got == made(
                    old(self).row(s as int),
                    old(self).form().first,
                ) && old(self).row(s as int).left > 0
            },
        ensures
            final(self).inv(),
            final(self).but(*old(self), s as int) && final(self).order() == old(self).order()
                && final(self).free() == old(self).free(),
            final(self).tokens_of_slot(s as int) == old(self).tokens_of_slot(s as int)
                && final(self).owns() == old(self).owns(),
            final(self).row(s as int) == (RequestSlotEntry {
                old: (old(self).row(s as int).old + n) as u32,
                at: final(self).row(s as int).at,
                ..old(self).row(s as int)
            }),
            final(self).row(s as int).at.page == old(self).row(s as int).at.page + full,
    {
        let ghost was = *self;
        let i = s as usize;
        proof {
            self.lemma_live(s as int);
            reveal(slot_entry_right);
        }
        let r = &self.entries[i];
        let (size, begin) = (self.cells_per_page, r.old);
        let mut c = r.at;
        let mut left = n;
        let mut full: u32 = 0;
        while left > 0
            invariant
                left <= n && begin + n < u32::MAX,
                at(c, size as nat, (begin + n - left) as nat),
                c.page == was.row(s as int).at.page + full,
                full <= n - left,
            ensures
                left == 0,
            decreases left,
        {
            let (more, whole) = c.fill(size, left, Ghost((begin + n - left) as nat));
            left = more;
            if !whole {
                break;
            }
            full += 1;
        }
        self.entries[i].at = c;
        self.entries[i].old = begin + n;
        proof {
            assert(self.tokens_of_slot(s as int) == was.tokens_of_slot(s as int));
            assert(slot_entry_right(
                self.entries@[s as int],
                self.tokens_of_slot(s as int),
                self.cells_per_page,
                self.vocab,
                self.form,
            )) by {
                reveal(slot_entry_right);
            }
            assert(request_slot_placements(self.entries@) =~= request_slot_placements(
                was.entries@,
            ));
            assert(self.but(was, s as int)) by {
                reveal(RequestSlotTable::but);
            }
        }
        full
    }

    /// Judges the oldest output of request slot `s` that was still to come: `token_id`, of which
    /// the rule says `v`. Only the rule knows what ends a request. Two things the request slot
    /// decides by itself, whatever `v` is: an output that is no token of the vocabulary is a fault,
    /// and a request ends with the last output that it may be given. `r`: what became of it. A rule
    /// without `words` gives no token: then `token_id` says nothing, and the text stays as it is.
    pub fn judge(&mut self, s: u16, token_id: u32, v: RuleVerdict) -> (r: RuleVerdict)
        requires
            old(self).inv(),
            s < old(self).request_slots() && old(self).row(s as int).live && !old(self).row(
                s as int,
            ).over,
            // It waits for at least one output, and this is the oldest of them.
            old(self).row(s as int).got < made(old(self).row(s as int), old(self).form().first),
        ensures
            r == if v is Fault || old(self).form().words && token_id >= old(self).sizes().1 {
                RuleVerdict::Fault
            } else if v is Ends || old(self).row(s as int).left == 1 {
                RuleVerdict::Ends
            } else {
                RuleVerdict::Goes
            },
            final(self).inv(),
            final(self).but(*old(self), s as int) && final(self).order() == old(self).order()
                && final(self).free() == old(self).free(),
            final(self).owns() == old(self).owns(),
            r is Fault ==> final(self).tokens_of_slot(s as int) == old(self).tokens_of_slot(
                s as int,
            ) && final(self).row(s as int) == (RequestSlotEntry {
                over: true,
                ..old(self).row(s as int)
            }),
            !(r is Fault) ==> {
                &&& final(self).tokens_of_slot(s as int) == if old(self).form().words {
                    old(self).tokens_of_slot(s as int).push(token_id)
                } else {
                    old(self).tokens_of_slot(s as int)
                }
                &&& final(self).row(s as int) == entry_given_output(
                    old(self).row(s as int),
                    old(self).form(),
                    token_id,
                    r is Ends,
                )
            },
    {
        let i = s as usize;
        let r = if matches!(v, RuleVerdict::Fault) || self.form.words && token_id >= self.vocab {
            RuleVerdict::Fault
        } else if matches!(v, RuleVerdict::Ends) || self.entries[i].left == 1 {
            RuleVerdict::Ends
        } else {
            RuleVerdict::Goes
        };
        proof {
            self.lemma_live(s as int);
            reveal(slot_entry_right);
        }
        if matches!(r, RuleVerdict::Fault) {
            self.end(s);
        } else if !self.form.words {
            self.given_a_block(s, matches!(r, RuleVerdict::Ends));
        } else {
            self.given(s, token_id, matches!(r, RuleVerdict::Ends));
        }
        r
    }

    /// Marks the request in slot `s` as over.
    fn end(&mut self, s: u16)
        requires
            old(self).inv(),
            s < old(self).request_slots() && old(self).row(s as int).live,
        ensures
            final(self).inv(),
            final(self).but(*old(self), s as int) && final(self).order@ == old(self).order@
                && final(self).free@ == old(self).free@,
            final(self).tokens_of_slot(s as int) == old(self).tokens_of_slot(s as int)
                && final(self).own@ == old(self).own@,
            final(self).row(s as int) == (RequestSlotEntry {
                over: true,
                ..old(self).row(s as int)
            }),
    {
        let ghost was = *self;
        proof {
            self.lemma_live(s as int);
            self.lemma_held(s as int);
            reveal(slot_entry_right);
        }
        self.entries[s as usize].over = true;
        proof {
            assert(self.tokens_of_slot(s as int) == was.tokens_of_slot(s as int));
            assert(slot_entry_right(
                self.entries@[s as int],
                self.tokens_of_slot(s as int),
                self.cells_per_page,
                self.vocab,
                self.form,
            ));
            assert(request_slot_placements(self.entries@) =~= request_slot_placements(
                was.entries@,
            ));
            assert(self.but(was, s as int)) by {
                reveal(RequestSlotTable::but);
            }
        }
    }

    /// Request slot `s` was given an output that is no token, and is `over` with it or not.
    fn given_a_block(&mut self, s: u16, over: bool)
        requires
            old(self).inv(),
            s < old(self).request_slots() && old(self).row(s as int).live && !old(self).row(
                s as int,
            ).over && !old(self).form().words,
            old(self).row(s as int).left > 0 && (old(self).row(s as int).left == 1 ==> over),
            old(self).row(s as int).got < made(old(self).row(s as int), old(self).form().first),
        ensures
            final(self).inv(),
            final(self).but(*old(self), s as int) && final(self).order@ == old(self).order@
                && final(self).free@ == old(self).free@,
            final(self).tokens_of_slot(s as int) == old(self).tokens_of_slot(s as int)
                && final(self).own@ == old(self).own@,
            final(self).row(s as int) == entry_given_output(
                old(self).row(s as int),
                old(self).form(),
                0,
                over,
            ),
    {
        let ghost was = *self;
        let i = s as usize;
        proof {
            self.lemma_live(s as int);
            self.lemma_held(s as int);
            reveal(slot_entry_right);
        }
        let r = RequestSlotEntry {
            left: self.entries[i].left - 1,
            got: self.entries[i].got + 1,
            over,
            ..self.entries[i]
        };
        self.entries[i] = r;
        proof {
            assert(self.tokens_of_slot(s as int) == was.tokens_of_slot(s as int));
            assert(slot_entry_right(
                self.entries@[s as int],
                self.tokens_of_slot(s as int),
                self.cells_per_page,
                self.vocab,
                self.form,
            ));
            assert(request_slot_placements(self.entries@) =~= request_slot_placements(
                was.entries@,
            ));
            assert(self.but(was, s as int)) by {
                reveal(RequestSlotTable::but);
            }
        }
    }

    /// Gives `token_id` to request slot `s`; `over` says whether the request ends with it.
    fn given(&mut self, s: u16, token_id: u32, over: bool)
        requires
            old(self).inv(),
            s < old(self).request_slots() && old(self).row(s as int).live && old(self).row(
                s as int,
            ).left > 0 && (old(self).row(s as int).left == 1 ==> over),
            old(self).form().words && old(self).row(s as int).got < made(
                old(self).row(s as int),
                old(self).form().first,
            ) && !old(self).row(s as int).over,
            token_id < old(self).vocab,
        ensures
            final(self).inv(),
            final(self).but(*old(self), s as int) && final(self).order@ == old(self).order@
                && final(self).free@ == old(self).free@,
            final(self).tokens_of_slot(s as int) == old(self).tokens_of_slot(s as int).push(
                token_id,
            ) && final(self).own@ == old(self).own@,
            final(self).row(s as int) == entry_given_output(
                old(self).row(s as int),
                old(self).form(),
                token_id,
                over,
            ),
    {
        let ghost was = *self;
        let i = s as usize;
        // At a place that divides by four, so a page that is full has all its tokens on the list.
        let all = self.entries[i].held >= 3 || self.entries[i].len % 4 == 3;
        proof {
            self.lemma_held(s as int);
        }
        if all {
            self.bring(s);
        }
        proof {
            reveal(RequestSlotTable::but);
            assert(self.sizes() == was.sizes());
        }
        self.append(s, token_id, over, all);
        proof {
            assert(self.but(was, s as int)) by {
                reveal(RequestSlotTable::but);
            }
        }
    }

    /// [`RequestSlotTable::given`], where the token goes to the list (`all`: none is in the entry),
    /// or into the entry, which has room.
    fn append(&mut self, s: u16, token_id: u32, over: bool, all: bool)
        requires
            old(self).inv(),
            s < old(self).request_slots() && old(self).row(s as int).live && old(self).row(
                s as int,
            ).left > 0 && (old(self).row(s as int).left == 1 ==> over),
            old(self).form().words && old(self).row(s as int).got < made(
                old(self).row(s as int),
                old(self).form().first,
            ) && !old(self).row(s as int).over,
            token_id < old(self).vocab,
            if all {
                old(self).entries@[s as int].held == 0
            } else {
                old(self).entries@[s as int].held < 3 && old(self).tokens_of_slot(s as int).len()
                    % 4 != 3
            },
        ensures
            final(self).inv(),
            final(self).but(*old(self), s as int) && final(self).order@ == old(self).order@
                && final(self).free@ == old(self).free@,
            final(self).tokens_of_slot(s as int) == old(self).tokens_of_slot(s as int).push(
                token_id,
            ) && final(self).own@ == old(self).own@,
            final(self).row(s as int) == entry_given_output(
                old(self).row(s as int),
                old(self).form(),
                token_id,
                over,
            ),
    {
        let ghost was = *self;
        let i = s as usize;
        proof {
            self.lemma_live(s as int);
            self.lemma_held(s as int);
            assert(self.entries@[i as int].len + 1 < u32::MAX && self.entries@[i as int].got + 1
                < u32::MAX) by {
                reveal(slot_entry_right);
            }
        }
        let mut r = RequestSlotEntry {
            last_token: token_id,
            left: self.entries[i].left - 1,
            got: self.entries[i].got + 1,
            over,
            len: self.entries[i].len + 1,
            ..self.entries[i]
        };
        if all {
            self.tokens_by_slot[i].token_ids.push(token_id);
        } else {
            let mut last = r.last;
            last[r.held as usize] = token_id;
            r.last = last;
            let held = r.held + 1;
            r.held = held;
        }
        self.entries[i] = r;
        proof {
            lemma_token_given(
                (was.entries@[s as int], was.tokens_by_slot@[s as int]),
                (self.entries@[s as int], self.tokens_by_slot@[s as int]),
                token_id,
            );
            lemma_right_given(
                was.entries@[s as int],
                self.entries@[s as int],
                was.tokens_of_slot(s as int),
                token_id,
                (self.cells_per_page, self.vocab),
                self.form,
            );
            assert(request_slot_placements(self.entries@) =~= request_slot_placements(
                was.entries@,
            ));
            assert(self.but(was, s as int)) by {
                reveal(RequestSlotTable::but);
            }
        }
    }

    /// Gives a request a request slot and the next batch index. `prompt` is swapped with the
    /// request slot's list of tokens, so no token is copied here, and the caller gets the last
    /// request's list back, without up to three of its last tokens, to build the next prompt in.
    /// The list does not grow later if it has room for the answer. `own` is swapped with what the
    /// last request left there. `cached_pages`: how many pages, the first of its prompt, the
    /// request goes on from; fewer than the prompt has. `None`: every request slot is taken.
    pub fn admit(
        &mut self,
        prompt: &mut Vec<u32>,
        own: &mut Option<S>,
        most: u32,
        cached_pages: u32,
    ) -> (r: Option<u16>)
        requires
            old(self).inv(),
            old(prompt)@.len() > 0 && old(prompt)@.len() + most < u32::MAX && most > 0 && *old(
                own,
            ) is Some,
            cached_pages * old(self).sizes().0 < old(prompt)@.len(),
        ensures
            final(self).inv(),
            r is None <==> old(self).free().len() == 0,
            r is None ==> *final(self) == *old(self) && *final(prompt) == *old(prompt)
                && *final(own) == *old(own),
            r matches Some(s) ==> {
                &&& s == old(self).free().last() && final(self).but(*old(self), s as int)
                &&& final(self).order() == old(self).order().push(s) && final(self).free() == old(
                    self,
                ).free().drop_last()
                &&& s < final(self).request_slots() && final(self).tokens_of_slot(s as int) == old(
                    prompt,
                )@
                &&& final(self).owns() == old(self).owns().update(s as int, *old(own))
                    && *final(own) == old(self).owns()[s as int]
                &&& final(self).row(s as int) matches x && x.live && !x.over && x.old
                    == cached_pages * old(self).sizes().0 && x.prompt == old(prompt)@.len()
                    && x.left == most && x.got == 0 && x.place == old(self).order().len()
                    && x.at.page == cached_pages && x.at.cell == 0
            },
    {
        if self.free.is_empty() {
            return None;
        }
        let ghost (was, asked) = (*self, prompt@);
        let s = self.free.pop()?;
        proof {
            lemma_comes(request_slot_placements(was.entries@), was.order@, was.free@);
            super::order::lemma_fewer_rows(
                request_slot_placements(was.entries@),
                was.order@,
                was.free@,
            );
        }
        let i = s as usize;
        let place = self.order.len() as u16;
        self.order.push(s);
        let old = cached_pages * self.cells_per_page as u32;
        let c = Cursor::after_pages(cached_pages, Ghost(self.cells_per_page as nat));
        self.entries[i] = RequestSlotEntry {
            last_token: 0,
            old,
            prompt: prompt.len() as u32,
            left: most,
            got: 0,
            at: c,
            place,
            live: true,
            over: false,
            last: [0;3],
            held: 0,
            len: prompt.len() as u32,
        };
        core::mem::swap(&mut self.tokens_by_slot[i].token_ids, prompt);
        core::mem::swap(&mut self.own[i], own);
        proof {
            assert(self.tokens_of_slot(s as int) =~= asked);
            assert(slot_entry_right(
                self.entries@[s as int],
                self.tokens_of_slot(s as int),
                self.cells_per_page,
                self.vocab,
                self.form,
            )) by {
                reveal(slot_entry_right);
            }
            assert(request_slot_placements(self.entries@) =~= request_slot_placements(
                was.entries@,
            ).update(
                s as int,
                RequestSlotPlacement { live: true, place: was.order@.len() as int },
            ));
            assert(self.but(was, s as int)) by {
                reveal(RequestSlotTable::but);
            }
        }
        Some(s)
    }

    /// The request in slot `s` leaves the record: the last batched request moves to its batch
    /// index. Returns the batch index that it had and the one that the moved request had. The
    /// request slot is not free yet ([`RequestSlotTable::freed`]).
    pub fn leave(&mut self, s: u16) -> (r: (u16, u16))
        requires
            old(self).inv(),
            s < old(self).request_slots() && old(self).row(s as int).live,
        ensures
            final(self).inv(),
            r.0 == old(self).row(s as int).place && r.1 == old(self).order().len() - 1,
            final(self).order() == closed_up(old(self).order(), r.0 as int) && final(self).free()
                == old(self).free(),
            final(self).request_slots() == old(self).request_slots() && final(self).sizes() == old(
                self,
            ).sizes() && final(self).form() == old(self).form() && final(self).owns() == old(
                self,
            ).owns(),
            // While its last record runs, the request slot's numbers and tokens can still be read.
            final(self).row(s as int) == (RequestSlotEntry {
                live: false,
                ..old(self).row(s as int)
            }) && !final(self).free().contains(s),
            forall|x: int|
                0 <= x < old(self).request_slots() ==> #[trigger] final(self).tokens_of_slot(x)
                    == old(self).tokens_of_slot(x),
            forall|x: int|
                0 <= x < old(self).request_slots() && x != s ==> #[trigger] final(self).row(x)
                    == if x == old(self).order().last() {
                    RequestSlotEntry { place: r.0, ..old(self).row(x) }
                } else {
                    old(self).row(x)
                },
    {
        let ghost was = *self;
        let i = s as usize;
        proof {
            self.lemma_live(s as int);
            lemma_placed(request_slot_placements(self.entries@), self.order@, self.free@);
            lemma_leaves(request_slot_placements(self.entries@), self.order@, self.free@, s);
            super::order::lemma_fewer_rows(
                request_slot_placements(was.entries@),
                was.order@,
                was.free@,
            );
        }
        let gone = self.entries[i].place;
        let last = (self.order.len() - 1) as u16;
        let moved = self.order[last as usize];
        self.entries[moved as usize].place = gone;
        self.entries[i].live = false;
        let _s = self.order.swap_remove(gone as usize);
        proof {
            assert(self.order@ =~= closed_up(was.order@, gone as int));
            assert(request_slot_placements(self.entries@) =~= request_slots_closed_up(
                request_slot_placements(was.entries@),
                was.order@,
                s as int,
            ));
            assert forall|x: int| 0 <= x < was.entries@.len() implies only_moved(
                was.entries@[x],
                #[trigger] self.entries@[x],
            ) by {
                reveal(only_moved);
            }
            self.lemma_same_requests(was);
        }
        (gone, last)
    }

    /// Swaps the batched requests at batch indices `a` and `b` of the record. The request slots
    /// stay where they are, and the caller has to swap the two rows of the page table as well.
    pub fn swap(&mut self, a: u16, b: u16)
        requires
            old(self).inv(),
            a < old(self).order().len() && b < old(self).order().len(),
        ensures
            final(self).inv(),
            final(self).order() == swapped(old(self).order(), a as int, b as int)
                && final(self).free() == old(self).free(),
            final(self).request_slots() == old(self).request_slots() && final(self).sizes() == old(
                self,
            ).sizes() && final(self).form() == old(self).form() && final(self).owns() == old(
                self,
            ).owns(),
            forall|x: int|
                0 <= x < old(self).request_slots() ==> #[trigger] final(self).tokens_of_slot(x)
                    == old(self).tokens_of_slot(x),
            forall|x: int|
                0 <= x < old(self).request_slots() ==> #[trigger] final(self).row(x) == if x == old(
                    self,
                ).order()[b as int] {
                    RequestSlotEntry { place: a, ..old(self).row(x) }
                } else if x == old(self).order()[a as int] {
                    RequestSlotEntry { place: b, ..old(self).row(x) }
                } else {
                    old(self).row(x)
                },
    {
        let ghost was = *self;
        proof {
            lemma_placed(request_slot_placements(self.entries@), self.order@, self.free@);
            lemma_swapped(
                request_slot_placements(self.entries@),
                self.order@,
                self.free@,
                a as int,
                b as int,
            );
        }
        let (s, t) = (self.order[a as usize], self.order[b as usize]);
        self.entries[s as usize].place = b;
        self.entries[t as usize].place = a;
        self.order.set(a as usize, t);
        self.order.set(b as usize, s);
        proof {
            assert(self.order@ =~= swapped(was.order@, a as int, b as int));
            assert(request_slot_placements(self.entries@) =~= request_slots_swapped(
                request_slot_placements(was.entries@),
                was.order@,
                a as int,
                b as int,
            ));
            assert forall|x: int| 0 <= x < was.entries@.len() implies only_moved(
                was.entries@[x],
                #[trigger] self.entries@[x],
            ) by {
                reveal(only_moved);
            }
            self.lemma_same_requests(was);
        }
    }

    /// Frees request slot `s`, whose last record is over: the next request may have it.
    pub fn freed(&mut self, s: u16)
        requires
            old(self).inv(),
            s < old(self).request_slots() && !old(self).row(s as int).live && !old(
                self,
            ).free().contains(s),
        ensures
            final(self).inv(),
            final(self).free() == old(self).free().push(s) && final(self).order() == old(
                self,
            ).order(),
            final(self).request_slots() == old(self).request_slots() && final(self).sizes() == old(
                self,
            ).sizes() && final(self).form() == old(self).form() && final(self).owns() == old(
                self,
            ).owns(),
            forall|x: int|
                0 <= x < old(self).request_slots() ==> #[trigger] final(self).row(x) == old(
                    self,
                ).row(x) && final(self).tokens_of_slot(x) == old(self).tokens_of_slot(x),
    {
        proof {
            lemma_freed(request_slot_placements(self.entries@), self.order@, self.free@, s);
        }
        self.free.push(s);
    }
}

} // verus!
#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, reason = "a test that cannot set up fails")]
    use super::{RequestSlotEntry, RequestSlotTable, RuleVerdict, StepForm};

    const TOKENS: StepForm = StepForm {
        first: true,
        words: true,
        apart: false,
    };
    const ROUNDS: StepForm = StepForm {
        first: false,
        words: false,
        apart: true,
    };

    /// What a rule may keep of a request: a list of stop tokens and eight settings.
    #[derive(Clone, PartialEq, Debug)]
    struct Kept {
        stops: Vec<u32>,
        settings: [u32; 8],
    }

    impl Kept {
        /// A rule's verdict on `token_id`, of a request that may be given `left` more. A token is
        /// below 100.
        fn says(&self, token_id: u32, left: u32) -> RuleVerdict {
            match token_id {
                100.. => RuleVerdict::Fault,
                _ if left == 1 || self.stops.contains(&token_id) => RuleVerdict::Ends,
                _ => RuleVerdict::Goes,
            }
        }
    }

    /// Any of several stop tokens ends a request, the one in the middle too, and each request has
    /// its own list and its own settings, of any number.
    #[test]
    fn every_stop_token_of_a_request_ends_it() {
        for (n, stop) in [128_001u32, 128_008, 128_009].into_iter().enumerate() {
            let mut request_slot_table: RequestSlotTable<Vec<Vec<u32>>> =
                RequestSlotTable::new(2, 16, 200_000, 64, TOKENS);
            let lists = [
                vec![vec![128_001, 128_008, 128_009], (0..8).collect()],
                vec![vec![7], vec![]],
            ];
            let request_slots = lists.clone().map(|x| {
                request_slot_table
                    .admit(&mut vec![1, 2], &mut Some(x), 9, 0)
                    .unwrap()
            });
            for (s, list) in request_slots.into_iter().zip(&lists) {
                assert_eq!(request_slot_table.own(s), Some(list));
                request_slot_table.note_launched_steps(s, 2);
                let ends = request_slot_table.own(s).unwrap()[0].contains(&stop);
                let said = request_slot_table.judge(
                    s,
                    stop,
                    if ends {
                        RuleVerdict::Ends
                    } else {
                        RuleVerdict::Goes
                    },
                );
                assert_eq!(said == RuleVerdict::Ends, ends);
                assert_eq!(
                    (
                        request_slot_table.request_slot_entry(s).over,
                        request_slot_table.request_slot_entry(s).last_token
                    ),
                    (s == request_slots[0], stop),
                    "stop token {n}"
                );
            }
        }
    }

    /// **With any number of steps in flight a request gets the same tokens**: each token is judged
    /// when its step is back, the oldest first, and no more steps go out than tokens may still be
    /// given. So no step runs for nothing except after a stop token, and in the end the request
    /// slot says what it says with one step in flight.
    #[test]
    fn a_request_slot_with_many_steps_in_flight_ends_as_with_one() {
        // Token `i` after the prompt, and the stop token.
        let (says, stop) = (|i: usize| (31 * i as u32 + 7) % 90, 95);
        for depth in 1..=8usize {
            for (most, ends) in [
                (1, 99),
                (2, 99),
                (7, 99),
                (20, 99),
                (20, 0),
                (20, 1),
                (20, 6),
                (9, 8),
            ] {
                let mut request_slot_table: RequestSlotTable<()> =
                    RequestSlotTable::new(1, 4, 100, 64, TOKENS);
                let s = request_slot_table
                    .admit(&mut vec![1, 2, 3], &mut Some(()), most, 0)
                    .unwrap();
                request_slot_table.note_launched_steps(s, 3);
                let (mut out, mut judged, mut text) = (1usize, 0usize, vec![1u32, 2, 3]);
                while !request_slot_table.request_slot_entry(s).over {
                    while out < depth && judged + out < most as usize {
                        request_slot_table.went_ahead(s);
                        out += 1;
                    }
                    let token_id = if judged == ends { stop } else { says(judged) };
                    request_slot_table.judge(
                        s,
                        token_id,
                        if token_id == stop {
                            RuleVerdict::Ends
                        } else {
                            RuleVerdict::Goes
                        },
                    );
                    (out, judged) = (out - 1, judged + 1);
                    text.push(token_id);
                    let r = request_slot_table.request_slot_entry(s);
                    assert_eq!(
                        (r.last_token, r.left, request_slot_table.token_count(s)),
                        (token_id, most - judged as u32, text.len() as u32)
                    );
                    assert_eq!(
                        (
                            r.old as usize,
                            r.at.page as usize * 4 + usize::from(r.at.cell)
                        ),
                        (2 + judged + out, 2 + judged + out)
                    );
                    assert!(
                        request_slot_table.list(s).len() >= text.len() / 4 * 4
                            && text.starts_with(request_slot_table.list(s))
                    );
                    if out == 0 && !request_slot_table.request_slot_entry(s).over {
                        assert_eq!(request_slot_table.last_given_token_id(s), token_id);
                        request_slot_table.note_launched_steps(s, 1);
                        out = 1;
                    }
                }
                assert_eq!(
                    judged,
                    (ends + 1).min(most as usize),
                    "{depth} steps, {most} words"
                );
                assert!(
                    judged == ends + 1 || out == 0,
                    "nothing ran behind the last word that it may be given"
                );
                request_slot_table.settle(s);
                assert_eq!(request_slot_table.list(s), &text[..]);
            }
        }
    }

    /// 4,000 random moves are compared with plain lists: the tokens that a step takes in are the
    /// text's own, the batch has no hole, and a cursor is where a division says.
    #[test]
    fn the_request_slots_say_what_plain_lists_say() {
        assert_eq!(
            (
                size_of::<RequestSlotEntry>(),
                align_of::<RequestSlotEntry>()
            ),
            (64, 64)
        );
        let mut owns = std::collections::BTreeMap::new();
        let mut seed = 5u64;
        let mut below = |n: u32| {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((seed >> 33) % u64::from(n)) as u32
        };
        let mut request_slot_table: RequestSlotTable<Kept> =
            RequestSlotTable::new(5, 4, 100, 64, TOKENS);
        // Request slot, its text, its steps, the prompt's length.
        let mut plain: Vec<(u16, Vec<u32>, usize, usize)> = vec![];
        let mut ended = 0;
        for _ in 0..4_000 {
            if below(4) == 0 {
                let prompt: Vec<u32> = (0..1 + below(20)).map(|_| below(100)).collect();
                let cached_pages = below(prompt.len() as u32) / 4;
                let mut list = prompt.clone();
                let kept = Kept {
                    stops: vec![below(100), 7, below(100)],
                    settings: std::array::from_fn(|_| below(9)),
                };
                match request_slot_table.admit(
                    &mut list,
                    &mut Some(kept.clone()),
                    1 + below(20),
                    cached_pages,
                ) {
                    Some(s) => {
                        let n = prompt.len();
                        plain.push((s, prompt, 4 * cached_pages as usize, n));
                        owns.insert(s, kept);
                    }
                    None => assert_eq!(plain.len(), 5),
                }
            }
            assert_eq!(request_slot_table.live(), plain.len());
            if let n @ 1.. = request_slot_table.live() as u32 {
                let (a, b) = (below(n) as u16, below(n) as u16);
                let (s, t) = (
                    request_slot_table.request_slot(a.into()),
                    request_slot_table.request_slot(b.into()),
                );
                request_slot_table.swap(a, b);
                assert_eq!(
                    (
                        request_slot_table.request_slot(a.into()),
                        request_slot_table.request_slot(b.into())
                    ),
                    (t, s)
                );
                assert_eq!(
                    (
                        request_slot_table.request_slot_entry(t).place,
                        request_slot_table.request_slot_entry(s).place
                    ),
                    (a, b)
                );
            }
            for p in 0..request_slot_table.live() {
                let s = request_slot_table.request_slot(p);
                let (_, text, old, prompt) = plain.iter_mut().find(|x| x.0 == s).unwrap();
                let n = if old < prompt {
                    1 + below((*prompt - *old) as u32)
                } else {
                    1
                };
                if *old < *prompt {
                    assert_eq!(
                        request_slot_table.piece(s, n),
                        &text[*old..*old + n as usize]
                    );
                } else {
                    assert_eq!(request_slot_table.last_given_token_id(s), text[*old]);
                }
                let listed = request_slot_table.list(s);
                assert!(
                    text.starts_with(listed)
                        && text.len() <= listed.len() + 3
                        && listed.len() >= *prompt.max(&mut (text.len() / 4 * 4))
                );
                if below(10) == 0 {
                    request_slot_table.settle(s);
                    assert_eq!(request_slot_table.list(s), &text[..]);
                }
                request_slot_table.note_launched_steps(s, n);
                *old += n as usize;
                let at = request_slot_table.request_slot_entry(s).at;
                assert_eq!(
                    (at.page as usize, usize::from(at.cell)),
                    (*old / 4, *old % 4)
                );
            }
            for (s, text, old, prompt) in std::mem::take(&mut plain) {
                let word = below(104);
                let over = old >= prompt && {
                    let left = request_slot_table.request_slot_entry(s).left;
                    let v = owns[&s].says(word, left);
                    assert_eq!(request_slot_table.own(s), Some(&owns[&s]));
                    // Whatever the rule says, the request slot's own count and the vocabulary hold.
                    let given = if below(3) == 0 { RuleVerdict::Goes } else { v };
                    let stops = given == RuleVerdict::Goes && v == RuleVerdict::Ends && left > 1;
                    let v = if stops { RuleVerdict::Goes } else { v };
                    assert_eq!(request_slot_table.judge(s, word, given), v);
                    assert_eq!(
                        request_slot_table.request_slot_entry(s).over,
                        v != RuleVerdict::Goes
                    );
                    v != RuleVerdict::Goes
                };
                if over {
                    let last = request_slot_table.live() - 1;
                    let moved = request_slot_table.request_slot(last);
                    let (gone, from) = request_slot_table.leave(s);
                    assert_eq!(usize::from(from), last);
                    assert!(moved == s || request_slot_table.request_slot(gone.into()) == moved);
                    request_slot_table.freed(s);
                    ended += 1;
                } else {
                    let mut text = text;
                    if old >= prompt {
                        text.push(word);
                    }
                    plain.push((s, text, old, prompt));
                }
            }
        }
        assert!(ended > 500, "{ended}");
    }

    /// **A request whose steps are rounds is given one output a round, and as many as it may
    /// have.** Its text stays its prompt, its first round goes out before the prompt's record is
    /// back, and the number in the place of a token says nothing.
    #[test]
    fn a_request_slot_of_rounds_counts_outputs_and_keeps_its_prompt() {
        for (rounds, faulty) in [(1, None), (3, None), (3, Some(1)), (5, Some(0))] {
            let mut request_slot_table: RequestSlotTable<()> =
                RequestSlotTable::new(1, 4, 100, 64, ROUNDS);
            let prompt = [7, 8, 9, 10];
            let s = request_slot_table
                .admit(&mut prompt.to_vec(), &mut Some(()), rounds, 0)
                .unwrap();
            assert_eq!(request_slot_table.made(s), 0);
            request_slot_table.note_launched_steps(s, 4);
            let numbers = |request_slot_table: &RequestSlotTable<()>| {
                let r = request_slot_table.request_slot_entry(s);
                (r.old, r.got, request_slot_table.made(s), r.left, r.over)
            };
            assert_eq!(
                numbers(&request_slot_table),
                (4, 0, 0, rounds, false),
                "a prompt gives no output"
            );
            for n in 0..rounds {
                request_slot_table.went_round(s);
                assert_eq!(
                    numbers(&request_slot_table),
                    (5 + n, n, n + 1, rounds - n, false),
                    "round {n} is on its way"
                );
                let says = if faulty == Some(n) {
                    RuleVerdict::Fault
                } else {
                    RuleVerdict::Goes
                };
                // A number that is no token of the vocabulary, for a round gives none.
                let said = request_slot_table.judge(s, u32::MAX, says);
                if faulty == Some(n) {
                    assert_eq!(
                        (said, numbers(&request_slot_table)),
                        (RuleVerdict::Fault, (5 + n, n, n + 1, rounds - n, true))
                    );
                    break;
                }
                let ends = n + 1 == rounds;
                assert_eq!(
                    said == RuleVerdict::Ends,
                    ends,
                    "the last output ends it, whatever the rule says"
                );
                assert_eq!(
                    numbers(&request_slot_table),
                    (5 + n, n + 1, n + 1, rounds - n - 1, ends)
                );
            }
            assert_eq!(
                (
                    request_slot_table.list(s),
                    request_slot_table.token_count(s)
                ),
                (&prompt[..], 4),
                "no word came to the prompt"
            );
        }
    }
}
