//! **One question asked of every part of a check** (`PerPartCheck`), and two ways to ask it
//! (`CheckExecutor`): one part behind the other, or side by side on threads.
//!
//! Many checks of a deployment ask each plan, or each kept value, the same question, whose answer
//! rests on the plan data alone and speaks of that part alone. In which order such a question is
//! asked makes no difference to the answers. They are read in the order of the parts whoever asks,
//! so the refusal is that of the first part that refuses, and what the parts gave stands in their
//! order.
use std::collections::VecDeque;
use std::sync::Arc;
use vstd::prelude::*;
use vstd::thread::{spawn, JoinHandle};

verus! {

/// A question about one part of a check, a plan mostly, with all that it needs to be asked.
pub trait PerPartCheck: Sized {
    /// What a part gives with its yes: nothing where the yes alone counts.
    type Output: Send;

    /// How a part refuses.
    type Error: Send;

    /// What holds of the data before anybody asks.
    spec fn askable(&self) -> bool;

    /// How many parts there are.
    spec fn parts(&self) -> int;

    /// What a yes for part `p` says that gave `yes`.
    spec fn answered(&self, p: int, yes: Self::Output) -> bool;

    /// Asks it of part `p`. `steps` counts the work.
    fn ask(&self, p: usize, steps: &mut u64) -> (r: Result<Self::Output, Self::Error>)
        requires
            self.askable(),
            p < self.parts(),
        ensures
            r matches Ok(yes) ==> self.answered(p as int, yes),
    ;
}

/// Every part says yes to `q`, and `yeses` is what they gave, in the order of the parts.
#[verifier::opaque]
pub open spec fn all_answered<Q: PerPartCheck>(q: Q, yeses: Seq<Q::Output>) -> bool {
    yeses.len() == q.parts() && forall|p: int|
        0 <= p < q.parts() ==> #[trigger] q.answered(p, yeses[p])
}

/// Who asks. `'a` is how long the data of the questions lives.
pub trait CheckExecutor<'a> {
    /// **Asks `q` of all `parts` parts** and gives what they gave, in their order, or the refusal
    /// of the first part that refuses.
    fn every<Q: PerPartCheck + Send + Sync + 'a>(&self, q: Q, parts: usize, steps: &mut u64) -> (r:
        Result<Vec<Q::Output>, Q::Error>)
        requires
            q.askable(),
            parts == q.parts(),
        ensures
            r matches Ok(yeses) ==> all_answered(q, yeses@),
    ;
}

/// One part behind the other, on the caller's thread.
#[derive(Clone, Copy, Debug)]
pub struct Sequential;

impl<'a> CheckExecutor<'a> for Sequential {
    fn every<Q: PerPartCheck + Send + Sync + 'a>(&self, q: Q, parts: usize, steps: &mut u64) -> (r:
        Result<Vec<Q::Output>, Q::Error>) {
        let mut yeses: Vec<Q::Output> = Vec::new();
        let mut p: usize = 0;
        while p < parts
            invariant
                p <= parts,
                q.askable(),
                parts == q.parts(),
                yeses@.len() == p,
                forall|x: int| 0 <= x < p ==> #[trigger] q.answered(x, yeses@[x]),
            decreases parts - p,
        {
            yeses.push(q.ask(p, steps)?);
            p += 1;
        }
        proof {
            reveal(all_answered);
        }
        Ok(yeses)
    }
}

/// Side by side: each part on a thread of its own, at most `most` at once and one at least. The
/// next part starts when the first one in order has ended. All threads have ended when it returns.
#[derive(Clone, Copy, Debug)]
// verus-lint: allow(newtypes-at-home): a way to ask with its one setting, no number of another kind
pub struct Threaded {
    /// How many threads there are at once.
    pub most: u64,
}

/// What a part's thread gives back: its answer, and its count of the work.
type Said<Q> = (Result<<Q as PerPartCheck>::Output, <Q as PerPartCheck>::Error>, u64);

/// A yes of the thread `h` is one of part `p`. Opaque: the loop over the threads moves handles
/// about and never needs what is said of one, but where one starts and where it ends.
#[verifier::opaque]
spec fn speaks_of<Q: PerPartCheck>(h: JoinHandle<Said<Q>>, q: Q, p: int) -> bool {
    forall|s: Said<Q>| #[trigger] h.predicate(s) ==> (s.0 matches Ok(yes) ==> q.answered(p, yes))
}

/// Asks part `p` on a thread of its own.
fn ask_on_thread<Q: PerPartCheck + Send + Sync + 'static>(q: Arc<Q>, p: usize) -> (h: JoinHandle<
    Said<Q>,
>)
    requires
        q.askable(),
        p < q.parts(),
    ensures
        speaks_of(h, *q, p as int),
{
    let h = spawn(
        move || -> (s: Said<Q>)
            requires
                q.askable(),
                p < q.parts(),
            ensures
                s.0 matches Ok(yes) ==> q.answered(p as int, yes),
            {
                let mut steps: u64 = 0;
                let r = q.ask(p, &mut steps);
                (r, steps)
            },
    );
    proof {
        reveal(speaks_of);
    }
    h
}

/// The answer of part `p`'s thread. If the thread was lost to a panic, the part is asked here: what
/// happens then is what happens without threads.
fn answer_of<Q: PerPartCheck>(q: &Q, p: usize, h: JoinHandle<Said<Q>>) -> (s: Said<Q>)
    requires
        q.askable(),
        p < q.parts(),
        speaks_of(h, *q, p as int),
    ensures
        s.0 matches Ok(yes) ==> q.answered(p as int, yes),
{
    proof {
        reveal(speaks_of);
    }
    let ghost its = h;
    match h.join() {
        Ok(s) => {
            assert(its.predicate(s));
            s
        },
        Err(()) => {
            let mut steps: u64 = 0;
            let r = q.ask(p, &mut steps);
            (r, steps)
        },
    }
}

impl CheckExecutor<'static> for Threaded {
    #[allow(clippy::len_zero, reason = "vstd says nothing of a queue's is_empty")]
    fn every<Q: PerPartCheck + Send + Sync + 'static>(
        &self,
        q: Q,
        parts: usize,
        steps: &mut u64,
    ) -> (r: Result<Vec<Q::Output>, Q::Error>) {
        let ghost asked = q;
        let q = Arc::new(q);
        let most = if self.most == 0 {
            1
        } else {
            self.most
        };
        let mut threads: VecDeque<JoinHandle<Said<Q>>> = VecDeque::new();
        let mut yeses: Vec<Q::Output> = Vec::new();
        let mut refused: Option<Q::Error> = None;
        // Parts `0..done` have answered, and `done..next` are asked now. Behind a refusal no part
        // is asked any more.
        let mut done: usize = 0;
        let mut next: usize = 0;
        while threads.len() > 0 || (refused.is_none() && next < parts)
            invariant
                most > 0,
                *q == asked && q.askable() && parts == q.parts(),
                done + threads@.len() == next <= parts,
                forall|i: int|
                    0 <= i < threads@.len() ==> speaks_of(#[trigger] threads@[i], asked, done + i),
                refused is None ==> yeses@.len() == done && forall|p: int|
                    0 <= p < done ==> #[trigger] asked.answered(p, yeses@[p]),
            decreases 2 * (parts - next) + threads@.len(),
        {
            let ghost was = threads@;
            if refused.is_none() && next < parts && (threads.len() as u64) < most {
                threads.push_back(ask_on_thread(q.clone(), next));
                proof {
                    // The new thread stands last; the others stay where they are.
                    assert forall|i: int| 0 <= i < threads@.len() implies speaks_of(
                        #[trigger] threads@[i],
                        asked,
                        done + i,
                    ) by {
                        if i < was.len() {
                            assert(threads@[i] == was[i]);
                        }
                    }
                }
                next += 1;
            } else if let Some(h) = threads.pop_front() {
                assert(speaks_of(was[0], asked, done + 0));
                let (r, its) = answer_of(&*q, done, h);
                *steps = steps.saturating_add(its);
                match r {
                    // Behind a refusal nobody reads what the parts gave.
                    Ok(yes) => yeses.push(yes),
                    Err(why) => {
                        if refused.is_none() {
                            refused = Some(why);
                        }
                    },
                }
                proof {
                    // The first thread has gone: the one at `i` stood at `i + 1`, and its part is
                    // counted from one later.
                    assert forall|i: int| 0 <= i < threads@.len() implies speaks_of(
                        #[trigger] threads@[i],
                        asked,
                        done + 1 + i,
                    ) by {
                        assert(threads@[i] == was[i + 1]);
                        assert(done + 1 + i == done + (i + 1));
                    }
                }
                done += 1;
            }
        }
        if let Some(why) = refused {
            return Err(why);
        }
        proof {
            reveal(all_answered);
        }
        Ok(yeses)
    }
}

} // verus!
#[cfg(test)]
mod tests {
    use super::{CheckExecutor, Sequential, Threaded, PerPartCheck};
    use crate::refusal::{Refusal, Rule, Site};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;
    use std::time::Duration;

    /// Plans that say no, plans whose thread panics the first time, and what the threads did.
    #[derive(Default)]
    struct Watched {
        no: Vec<usize>,
        lost: Vec<usize>,
        now: AtomicUsize,
        most: AtomicUsize,
        asked: AtomicUsize,
    }

    struct Q(Arc<Watched>);

    fn no(p: usize) -> Refusal {
        Refusal::Failed {
            rule: Rule::Order,
            cause: "planted",
            site: Site {
                plan: Some(p as u64),
                ..Site::none()
            },
            values: vec![],
        }
    }

    impl PerPartCheck for Q {
        type Output = usize;
        type Error = Refusal;

        fn ask(&self, p: usize, steps: &mut u64) -> Result<usize, Refusal> {
            let w = &self.0;
            w.asked.fetch_add(1, Ordering::SeqCst);
            assert!(
                !w.lost.contains(&p) || std::thread::current().name().is_some(),
                "planted"
            );
            w.most
                .fetch_max(w.now.fetch_add(1, Ordering::SeqCst) + 1, Ordering::SeqCst);
            // The first plans take longest, so that threads end in another order than they began.
            std::thread::sleep(Duration::from_millis(20 / (p as u64 + 1)));
            w.now.fetch_sub(1, Ordering::SeqCst);
            *steps += p as u64;
            if w.no.contains(&p) {
                Err(no(p))
            } else {
                Ok(p * p)
            }
        }
    }

    fn asked(
        h: &impl CheckExecutor<'static>,
        plans: usize,
        no: &[usize],
        lost: &[usize],
    ) -> (Result<Vec<usize>, Refusal>, u64, Arc<Watched>) {
        let w = Arc::new(Watched {
            no: no.to_vec(),
            lost: lost.to_vec(),
            ..Watched::default()
        });
        let mut steps = 0;
        (h.every(Q(w.clone()), plans, &mut steps), steps, w)
    }

    /// What `parts` parts give, in their order.
    fn all(parts: usize) -> Result<Vec<usize>, Refusal> {
        Ok((0..parts).map(|p| p * p).collect())
    }

    #[test]
    fn both_ways_name_the_first_plan_that_refuses() {
        for no in [vec![], vec![0], vec![6], vec![5, 2, 7], vec![7, 6]] {
            let turn = asked(&Sequential, 8, &no, &[]).0;
            assert_eq!(
                turn,
                no.iter()
                    .min()
                    .map_or(all(8), |p| Err(super::tests::no(*p)))
            );
            for most in [0, 1, 3, 100] {
                assert_eq!(
                    asked(&Threaded { most }, 8, &no, &[]).0,
                    turn,
                    "{no:?} by {most}"
                );
            }
        }
    }

    #[test]
    fn every_plan_is_asked_once_and_never_more_than_most_at_once() {
        for (most, held) in [(0, 1), (1, 1), (3, 3)] {
            let (r, steps, w) = asked(&Threaded { most }, 9, &[], &[]);
            assert_eq!((r, steps, w.asked.load(Ordering::SeqCst)), (all(9), 36, 9));
            assert!(
                w.most.load(Ordering::SeqCst) <= held,
                "{} at once by {most}",
                w.most.load(Ordering::SeqCst)
            );
        }
        assert_eq!(asked(&Threaded { most: 4 }, 0, &[], &[]).0, all(0));
    }

    #[test]
    fn a_plan_whose_thread_was_lost_is_asked_again_here() {
        let (r, _, w) = asked(&Threaded { most: 4 }, 6, &[4], &[1]);
        assert_eq!((r, w.asked.load(Ordering::SeqCst)), (Err(no(4)), 7));
    }
}
