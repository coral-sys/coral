//! **A lock that can be tried without waiting** ([`TryLock`]): it has one holder at a time, who
//! takes the value out and puts it back. It is for a thread that must not wait while another
//! thread, which the system may have put to sleep, holds the value: that thread tries a few times
//! and then goes on without it.
//!
//! As with vstd's lock, a predicate that the lock is made with holds of the value whenever the lock
//! is free. Nothing proves that a holder puts the value back: if it does not, the lock stays taken.
use vstd::atomic_ghost::{AtomicBool, AtomicInvariantPredicate};
use vstd::atomic_with_ghost;
use vstd::cell::pcell_maybe_uninit::{PCell, PointsTo};
use vstd::cell::CellId;
#[cfg(verus_keep_ghost)]
use vstd::modes::tracked_swap;
use vstd::prelude::*;
use vstd::rwlock::RwLockPredicate;

verus! {

/// The lock's invariant: it holds the permission to the value exactly while it is free, and then
/// the value satisfies the lock's predicate.
pub struct TryLockInvariant;

impl<V, P: RwLockPredicate<V>> AtomicInvariantPredicate<
    (CellId, P),
    bool,
    Option<PointsTo<V>>,
> for TryLockInvariant {
    open spec fn atomic_inv(k: (CellId, P), taken: bool, right: Option<PointsTo<V>>) -> bool {
        &&& taken == (right is None)
        &&& right matches Some(p) ==> p.id() == k.0 && p.is_init() && k.1.inv(p.value())
    }
}

/// A lock around a value that satisfies the predicate `P` whenever the lock is free.
pub struct TryLock<V, P: RwLockPredicate<V>> {
    cell: PCell<V>,
    taken: AtomicBool<(CellId, P), Option<PointsTo<V>>, TryLockInvariant>,
}

/// What a holder has while the value is out. The value goes back in through [`TakenOut::put`].
pub struct TakenOut<'a, V, P: RwLockPredicate<V>> {
    right: Tracked<PointsTo<V>>,
    lock: &'a TryLock<V, P>,
}

impl<V, P: RwLockPredicate<V>> TryLock<V, P> {
    #[verifier::type_invariant]
    spec fn wf(&self) -> bool {
        self.taken.well_formed() && self.taken.constant().0 == self.cell.id()
    }

    /// The predicate that the value satisfies whenever the lock is free.
    pub closed spec fn pred(&self) -> P {
        self.taken.constant().1
    }

    /// A free lock with `v` in it.
    pub fn new(v: V, Ghost(pred): Ghost<P>) -> (l: Self)
        requires
            pred.inv(v),
        ensures
            l.pred() == pred,
    {
        let (cell, Tracked(right)) = PCell::<V>::new(v);
        let taken = AtomicBool::new(Ghost((cell.id(), pred)), false, Tracked(Some(right)));
        TryLock { cell, taken }
    }

    /// **Takes the value out, if the lock is free.** Never waits.
    pub fn try_take(&self) -> (r: Option<(V, TakenOut<'_, V, P>)>)
        ensures
            r matches Some((v, out)) ==> out.pred() == self.pred() && self.pred().inv(v),
    {
        proof {
            use_type_invariant(self);
        }
        let tracked mut right: Option<PointsTo<V>> = None;
        let was =
            atomic_with_ghost!(&self.taken => compare_exchange(false, true); returning was; ghost g => {
            if was is Ok {
                tracked_swap(&mut right, &mut g);
            }
        });
        match was {
            Ok(_) => {
                let tracked mut right = right.tracked_unwrap();
                let v = self.cell.take(Tracked(&mut right));
                Some((v, TakenOut { right: Tracked(right), lock: self }))
            },
            Err(_) => None,
        }
    }

    /// Takes the value out, if one of `tries` attempts finds the lock free.
    pub fn take_within(&self, tries: u32) -> (r: Option<(V, TakenOut<'_, V, P>)>)
        ensures
            r matches Some((v, out)) ==> out.pred() == self.pred() && self.pred().inv(v),
    {
        let mut left = tries;
        while left > 0
            decreases left,
        {
            let r = self.try_take();
            if r.is_some() {
                return r;
            }
            left -= 1;
        }
        None
    }

    /// Takes the value out, trying again until the lock is free: for a thread that may wait. It
    /// spins, and nothing proves that it returns.
    #[verifier::exec_allows_no_decreases_clause]
    pub fn take(&self) -> (r: (V, TakenOut<'_, V, P>))
        ensures
            r.1.pred() == self.pred() && self.pred().inv(r.0),
    {
        loop {
            if let Some(r) = self.try_take() {
                return r;
            }
        }
    }
}

impl<'a, V, P: RwLockPredicate<V>> TakenOut<'a, V, P> {
    #[verifier::type_invariant]
    spec fn wf(&self) -> bool {
        self.right@.id() == self.lock.cell.id() && self.right@.is_uninit()
    }

    /// The predicate that the value must satisfy when it goes back.
    pub closed spec fn pred(&self) -> P {
        self.lock.pred()
    }

    /// Puts `v` into the lock and frees it.
    pub fn put(self, v: V)
        requires
            self.pred().inv(v),
    {
        proof {
            use_type_invariant(&self);
            use_type_invariant(self.lock);
        }
        let TakenOut { right: whole, lock: l } = self;
        let tracked mut right = whole.get();
        l.cell.put(Tracked(&mut right), v);
        atomic_with_ghost!(&l.taken => store(false); ghost g => {
            g = Some(right);
        });
    }
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU32, Ordering};

    struct Any;
    impl<V> RwLockPredicate<V> for Any {}

    /// A thread that tries while the value is out gets nothing and does not wait; once it is back,
    /// it is as it was put.
    #[test]
    fn who_asks_while_it_is_taken_goes_on() {
        let l = TryLock::<u32, Any>::new(7, Ghost::assume_new());
        let (v, out) = l.try_take().unwrap();
        assert_eq!(v, 7);
        assert!(l.try_take().is_none() && l.take_within(100).is_none());
        out.put(8);
        let (v, out) = l.take_within(1).unwrap();
        assert_eq!(v, 8);
        out.put(v);
        assert_eq!(l.take().0, 8);
    }

    /// Two threads never have the value at once: each adds one to the number that it took out, and
    /// no addition is lost.
    #[test]
    fn one_holder_at_a_time() {
        let l = TryLock::<u32, Any>::new(0, Ghost::assume_new());
        let gave_up = AtomicU32::new(0);
        std::thread::scope(|s| {
            for _ in 0..4 {
                s.spawn(|| {
                    for _ in 0..20_000 {
                        match l.take_within(3) {
                            Some((v, out)) => out.put(v + 1),
                            None => {
                                gave_up.fetch_add(1, Ordering::Relaxed);
                                let (v, out) = l.take();
                                out.put(v + 1);
                            }
                        }
                    }
                });
            }
        });
        assert_eq!(l.take().0, 80_000, "{gave_up:?} gave up first");
    }
}
