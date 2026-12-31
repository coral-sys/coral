//! **The numbers of the auxiliary inputs of requests**: one number names the same bytes for good,
//! on every thread ([`ValueNumbers`]). A connection's thread asks for the number of a value. The
//! engine's thread gets only numbers, and compares no bytes.
//!
//! An entry is made once and never changed. Whoever gets a number also gets a fact that stays true
//! ([`Named`]). Two such facts of one ledger with the same number are of the same bytes
//! (`Named::lemma_one_value`). So where two batched requests have one number, their values are the
//! same.
//!
//! Equal bytes may have two numbers: when two connections register them at the same moment, or when
//! the ledger has dropped the older bytes. The cost is that a value is computed again, never a
//! wrong value. A mark of the bytes finds a candidate, and a comparison of all bytes decides. Both
//! run outside the lock, under which only a pointer is taken out or put in.
use coral_collections::try_lock::TryLock;
use coral_spec::model::value::{TensorCodec, TensorDataV, WordKindData};
use coral_runtime_plugin::plugin::tensor::TensorData;
use std::sync::Arc;
use vstd::prelude::*;
use vstd::resource::map::*; // glob: a named import of a ghost item breaks plain cargo
#[cfg(verus_keep_ghost)]
use vstd::resource::map::{GhostPersistentPointsTo, GhostPersistentSubmap};
use vstd::resource::Loc;
use vstd::rwlock::RwLockPredicate;

verus! {

/// How many values with the same mark are compared at most. Different bytes have the same mark only
/// if a client made them so, and each comparison reads all of them.
const ALIKE: usize = 4;

/// A value whose bytes the ledger still has.
struct Kept {
    /// The mark of its bytes (`TensorData::mark`): it finds a candidate, and proves nothing.
    mark: u64,
    number: u32,
    data: Arc<TensorData>,
    #[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "only proofs read it"))]
    known: Tracked<GhostPersistentPointsTo<nat, TensorDataV>>,
    /// How many requests that the session let in, and that are not over, have it as an auxiliary
    /// input, counted once for each use ([`ValueNumbers::kept`], [`ValueNumbers::over`]).
    asked: usize,
}

/// What the ledger's lock holds.
struct Ledger {
    /// Which bytes each number names, of every number that was ever given.
    #[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "only proofs read it"))]
    book: Tracked<GhostMapAuth<nat, TensorDataV>>,
    /// The next number. Numbers count up and are never given again.
    next: u32,
    /// The values whose bytes it still has, the most recently asked for last.
    kept: Vec<Kept>,
}

/// What the lock's invariant names: the ledger, and how many numbers may be given.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "only proofs read it"))]
ghost struct LedgerOf {
    id: Loc,
    most: u32,
}

impl RwLockPredicate<Ledger> for LedgerOf {
    closed spec fn inv(self, s: Ledger) -> bool {
        &&& s.book@.id() == self.id && s.next <= self.most
        &&& forall|n: nat| #[trigger] s.book@@.contains_key(n) ==> n < s.next
        &&& forall|i: int|
            0 <= i < s.kept@.len() ==> {
                let k = #[trigger] s.kept@[i];
                k.known@.id() == self.id && k.known@.key() == k.number as nat && k.known@.value()
                    == k.data@ && k.number < self.most
            }
    }
}

/// **A number, and the lasting fact that it names these bytes.**
pub struct Named {
    number: u32,
    data: Arc<TensorData>,
    #[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "only proofs read it"))]
    known: Tracked<GhostPersistentPointsTo<nat, TensorDataV>>,
}

impl Named {
    #[verifier::type_invariant]
    spec fn wf(&self) -> bool {
        self.known@.key() == self.number as nat && self.known@.value() == self.data@
    }

    /// The ledger that gave it.
    pub closed spec fn ledger(&self) -> Loc {
        self.known@.id()
    }

    /// The number.
    pub closed spec fn value_number(&self) -> nat {
        self.number as nat
    }

    /// The value that it names.
    pub closed spec fn spec_data(&self) -> TensorDataV {
        self.data@
    }

    /// The number.
    pub fn number(&self) -> (n: u32)
        ensures
            n as nat == self.value_number(),
    {
        self.number
    }

    /// The value.
    pub fn data(&self) -> (d: &TensorData)
        ensures
            d@ == self.spec_data(),
    {
        &self.data
    }

    /// The fact alone, for a map of all that a session knows.
    pub fn fact(&self) -> (f: Tracked<GhostPersistentPointsTo<nat, TensorDataV>>)
        ensures
            f@.id() == self.ledger() && f@.key() == self.value_number() && f@.value()
                == self.spec_data(),
    {
        proof {
            use_type_invariant(self);
        }
        let tracked f = self.known.borrow().duplicate();
        Tracked(f)
    }

    /// **One number of one ledger names one value.**
    pub proof fn lemma_one_value(tracked &self, tracked other: &Named)
        requires
            self.ledger() == other.ledger() && self.value_number() == other.value_number(),
        ensures
            self.spec_data() == other.spec_data(),
    {
        use_type_invariant(self);
        use_type_invariant(other);
        let tracked mut a = self.known.borrow().duplicate();
        a.intersection_agrees(other.known.borrow());
    }
}

/// **The elements of a value as they lie in the request that brought it**: integers of one kind,
/// shared and not copied.
pub struct IntegerElements {
    data: Arc<TensorData>,
    kind: WordKindData,
}

impl IntegerElements {
    #[verifier::type_invariant]
    spec fn right(&self) -> bool {
        self.data@.wf() && self.data@.codec == TensorCodec::Int(self.kind)
    }

    /// The value whose elements they are.
    pub closed spec fn spec_data(&self) -> TensorDataV {
        self.data@
    }

    /// Their bytes.
    pub fn bytes(&self) -> (b: &[u8])
        ensures
            b@ == self.spec_data().bytes,
    {
        self.data.bytes.as_slice()
    }

    /// Their number format, which is the value's own.
    pub fn kind(&self) -> (k: WordKindData)
        ensures
            self.spec_data().wf() && self.spec_data().codec == TensorCodec::Int(k),
    {
        proof {
            use_type_invariant(self);
        }
        self.kind
    }
}

impl Named {
    /// **Its elements as they lie.** `None`: the elements are not integers, or the number of bytes
    /// is not what the shape says.
    #[allow(clippy::question_mark, reason = "Verus reads the explicit exit")]
    pub fn integer_elements(&self) -> (r: Option<IntegerElements>)
        ensures
            r matches Some(w) ==> w.spec_data() == self.spec_data() && self.spec_data().wf()
                && self.spec_data().codec is Int,
    {
        if self.data().as_ref().words().is_none() {
            return None;
        }
        match self.data.codec {
            TensorCodec::Int(kind) => Some(IntegerElements { data: self.data.clone(), kind }),
            TensorCodec::Table(_) => None,
        }
    }
}

/// **An auxiliary input of a request, with the place in its prompt where it stands.**
pub struct AuxiliaryInput {
    /// Its kind: an index into the kinds of the rule's links.
    pub kind: usize,
    /// The token index in the prompt where it begins.
    pub token_index: usize,
    /// Its number and its bytes.
    pub value: Named,
}

/// What the numbers of the values `vs` name, by kind and number.
// verus-lint: allow(no-new-open-spec): the map of a request's line, which its lemmas take apart value by value
pub open spec fn named_by(vs: Seq<AuxiliaryInput>) -> Map<(nat, nat), TensorDataV>
    decreases vs.len(),
{
    if vs.len() == 0 {
        Map::empty()
    } else {
        named_by(vs.drop_last()).insert(
            (vs.last().kind as nat, vs.last().value.value_number()),
            vs.last().value.spec_data(),
        )
    }
}

/// **The ledger of a session**: which number names which bytes. Its threads share one, in an `Arc`.
pub struct ValueNumbers {
    lock: TryLock<Ledger, LedgerOf>,
    /// How many numbers it may give (`LedgerOf::most`).
    most: u32,
    /// How many values it keeps the bytes of. When there are more, one is dropped, the least
    /// recently asked for first.
    room: usize,
}

impl ValueNumbers {
    #[verifier::type_invariant]
    spec fn wf(&self) -> bool {
        self.lock.pred().most == self.most
    }

    /// The ledger's name.
    pub closed spec fn id(&self) -> Loc {
        self.lock.pred().id
    }

    /// How many numbers it may give.
    pub closed spec fn most(&self) -> u32 {
        self.lock.pred().most
    }

    /// An empty ledger that gives the numbers below `most` and keeps the bytes of `room` values.
    pub fn new(most: u32, room: usize) -> (r: Self)
        ensures
            r.most() == most,
    {
        let tracked (book, _none) = GhostMapAuth::<nat, TensorDataV>::new(Map::empty());
        let ghost pred = LedgerOf { id: book.id(), most };
        ValueNumbers {
            lock: TryLock::new(
                Ledger { book: Tracked(book), next: 0, kept: Vec::new() },
                Ghost(pred),
            ),
            most,
            room,
        }
    }

    /// An empty map of the facts that this ledger gives, for a caller that gathers them.
    pub fn nothing(&self) -> (r: Tracked<GhostPersistentSubmap<nat, TensorDataV>>)
        ensures
            r@.id() == self.id() && r@@ == Map::<nat, TensorDataV>::empty(),
    {
        let (s, held) = self.lock.take();
        let tracked none = s.book.borrow().empty().persist();
        held.put(s);
        Tracked(none)
    }

    /// **The number of the value `data`**: the one that it already has, if the ledger still has the
    /// same bytes, else a new one. `None`: every number is given, and the request is refused by
    /// name. Only a new value is copied; it can be megabytes, and a client waits for it.
    #[allow(clippy::len_zero, reason = "Verus specifies len, which the proof reads")]
    pub fn number(&self, data: &TensorData) -> (r: Option<Named>)
        ensures
            r matches Some(n) ==> n.ledger() == self.id() && n.value_number() < self.most()
                && n.spec_data() == data@,
    {
        proof {
            use_type_invariant(self);
        }
        let mark = data.mark();
        if let Some(n) = self.same(mark, data) {
            return Some(n);
        }
        let data = Arc::new(data.as_ref().to_data());
        let (mut s, held) = self.lock.take();
        if s.next >= self.most {
            held.put(s);
            return None;
        }
        let number = s.next;
        let tracked known;
        proof {
            known = s.book.borrow_mut().insert(number as nat, data@).persist();
        }
        s.next = number + 1;
        let tracked mine = known.duplicate();
        // Its bytes may be megabytes, so whoever holds them last frees them after the lock is
        // released.
        let _gone = if s.kept.len() >= self.room && s.kept.len() > 0 {
            // Drops the least recently asked for of the values whose requests are over. If there is
            // none, the least recently asked for of all: its requests keep its bytes and its number
            // all the same.
            let mut i: usize = 0;
            while i < s.kept.len() && s.kept[i].asked > 0
                invariant
                    i <= s.kept@.len(),
                decreases s.kept@.len() - i,
            {
                i += 1;
            }
            Some(
                s.kept.remove(
                    if i < s.kept.len() {
                        i
                    } else {
                        0
                    },
                ),
            )
        } else {
            None
        };
        if self.room > 0 {
            s.kept.push(Kept { mark, number, data: data.clone(), known: Tracked(known), asked: 0 });
        }
        held.put(s);
        Some(Named { number, data, known: Tracked(mine) })
    }

    /// The session let in a request with the auxiliary input `v`. A request that is refused, or
    /// whose client gives up before that, is never counted. The ledger may have dropped the value
    /// meanwhile: its number names its bytes all the same.
    pub fn kept(&self, v: &Named) {
        let (mut s, held) = self.lock.take();
        let mut i: usize = 0;
        while i < s.kept.len()
            invariant
                self.lock.pred().inv(s),
            decreases s.kept@.len() - i,
        {
            if s.kept[i].number == v.number {
                let mut k = s.kept.remove(i);
                k.asked = k.asked.saturating_add(1);
                s.kept.insert(i, k);
                break;
            }
            i += 1;
        }
        held.put(s);
    }

    /// A request that the session let in with the auxiliary input `v` is over ([`Self::kept`]).
    pub fn over(&self, v: &Named) {
        let (mut s, held) = self.lock.take();
        let mut i: usize = 0;
        while i < s.kept.len()
            invariant
                self.lock.pred().inv(s),
            decreases s.kept@.len() - i,
        {
            if s.kept[i].number == v.number {
                let mut k = s.kept.remove(i);
                k.asked = k.asked.saturating_sub(1);
                s.kept.insert(i, k);
                break;
            }
            i += 1;
        }
        held.put(s);
    }

    /// The number that the value `data` has: that of a value with this mark and the same bytes. A
    /// value with the same mark and other bytes is passed over. Only the last [`ALIKE`] values with
    /// the mark are compared; equal bytes that lie before them get another number.
    fn same(&self, mark: u64, data: &TensorData) -> (r: Option<Named>)
        ensures
            r matches Some(n) ==> n.ledger() == self.id() && n.value_number() < self.most()
                && n.spec_data() == data@,
    {
        let (s, held) = self.lock.take();
        let mut alike: Vec<Named> = Vec::new();
        // The most recently asked for value is last in the list.
        let mut i: usize = s.kept.len();
        while i > 0 && alike.len() < ALIKE
            invariant
                i <= s.kept@.len() && self.lock.pred().inv(s),
                forall|x: int|
                    0 <= x < alike@.len() ==> (#[trigger] alike@[x]).ledger() == self.id()
                        && alike@[x].value_number() < self.most(),
            decreases i,
        {
            i -= 1;
            let k = &s.kept[i];
            if k.mark == mark {
                let tracked mine = k.known.borrow().duplicate();
                alike.push(Named { number: k.number, data: k.data.clone(), known: Tracked(mine) });
            }
        }
        held.put(s);
        while let Some(n) = alike.pop()
            invariant
                forall|x: int|
                    0 <= x < alike@.len() ==> (#[trigger] alike@[x]).ledger() == self.id()
                        && alike@[x].value_number() < self.most(),
            decreases alike@.len(),
        {
            let kept: &TensorData = &n.data;
            if kept.as_ref().same(&data.as_ref()) {
                self.asked_again(n.number);
                return Some(n);
            }
        }
        None
    }

    /// A client asks for the value `number`, which becomes the most recently asked for. The ledger
    /// may have dropped it meanwhile: its number names its bytes all the same.
    fn asked_again(&self, number: u32) {
        let (mut s, held) = self.lock.take();
        let mut i: usize = s.kept.len();
        while i > 0
            invariant
                i <= s.kept@.len() && self.lock.pred().inv(s),
            decreases i,
        {
            i -= 1;
            if s.kept[i].number == number {
                let k = s.kept.remove(i);
                s.kept.push(k);
                break;
            }
        }
        held.put(s);
    }
}

} // verus!
#[cfg(test)]
#[path = "numbers_tests.rs"]
mod tests;
