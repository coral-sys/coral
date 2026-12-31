//! How a call holds its session's state: it takes the state out, and puts it back at its end.
use vstd::prelude::*;

verus! {

/// **A state that a panic loses.** A call moves the state out and puts it back at its end. A panic
/// in between drops the state while the stack unwinds, so every later call finds none, and none
/// goes on from a half-made change.
pub struct Guarded<S> {
    /// The state. `None` after a call that did not reach its end.
    inner: Option<S>,
}

impl<S> Guarded<S> {
    /// The state is there.
    pub closed spec fn whole(&self) -> bool {
        self.inner is Some
    }

    /// The state, while it is there.
    pub closed spec fn value(&self) -> S {
        self.inner->0
    }

    /// `s`, guarded.
    pub fn new(s: S) -> (g: Self)
        ensures
            g.whole() && g.value() == s,
    {
        Guarded { inner: Some(s) }
    }

    /// The state, to read.
    pub fn get(&self) -> (s: Option<&S>)
        ensures
            s is Some == self.whole(),
            s matches Some(x) ==> *x == self.value(),
    {
        self.inner.as_ref()
    }

    /// The state, moved out: the call that takes it puts it back.
    pub fn take(&mut self) -> (s: Option<S>)
        ensures
            !final(self).whole() && s is Some == old(self).whole(),
            s matches Some(x) ==> x == old(self).value(),
    {
        self.inner.take()
    }

    /// Puts the state back at the end of a call.
    pub fn put(&mut self, s: S)
        ensures
            final(self).whole() && final(self).value() == s,
    {
        self.inner = Some(s);
    }

    /// Whether the state is there.
    pub fn is_whole(&self) -> (b: bool)
        ensures
            b == self.whole(),
    {
        self.inner.is_some()
    }

    /// The state, for good, as a close takes it.
    pub fn end(self) -> (s: Option<S>)
        ensures
            s is Some == self.whole(),
            s matches Some(x) ==> x == self.value(),
    {
        self.inner
    }
}

} // verus!
#[cfg(test)]
mod tests {
    use super::Guarded;
    use std::panic::{catch_unwind, AssertUnwindSafe};

    #[test]
    #[allow(clippy::panic, reason = "the planted panic")]
    fn a_call_that_panics_loses_the_state() {
        let mut g = Guarded::new(7);
        let call = catch_unwind(AssertUnwindSafe(|| {
            let _s = g.take();
            panic!("planted")
        }));
        assert!(call.is_err() && !g.is_whole() && g.take().is_none());
        g.put(8);
        assert_eq!(g.end(), Some(8));
    }
}
