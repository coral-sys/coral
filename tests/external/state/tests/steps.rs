//! Requests on the rings, step by step, against a model that knows nothing of rings: a plain list
//! of all values that a request ever wrote. A test run, not verified.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use external_state::rings::{Request, Rings, StepValues};
use external_state::store::RingRefusal;

/// All values of one request, the first one first. Nothing is ever written over here.
#[derive(Default)]
struct Plain {
    all: Vec<i64>,
}

impl Plain {
    /// The value so many steps back.
    fn back(&self, steps: usize) -> Option<i64> {
        self.all.iter().rev().nth(steps - 1).copied()
    }

    fn step(&mut self, input: u32) -> (Option<i64>, Option<i64>, i64) {
        let (near, far) = (self.back(1), self.back(3));
        let out = (i64::from(input) + 3 * near.unwrap_or(0) + 5 * far.unwrap_or(0)) % 65521;
        self.all.push(out);
        (near, far, out)
    }
}

fn plain(x: StepValues) -> (Option<i64>, Option<i64>, i64) {
    (
        x.near.map(i64::from),
        x.far.map(i64::from),
        i64::from(x.out),
    )
}

/// One step on the rings, held against the model.
fn both(rings: &mut Rings, q: &mut Request, model: &mut Plain, input: u32) -> i64 {
    let ran = plain(rings.step(q, input).expect("the step is taken"));
    assert_eq!(
        ran,
        model.step(input),
        "step {} of the request",
        model.all.len()
    );
    ran.2
}

/// Two requests hold a place at once and take turns, unevenly. One ends, a third gets its place,
/// and the other goes on. The rings of the first two go round three times and more.
#[test]
fn each_request_reads_its_own_earlier_steps() {
    let mut rings = Rings::new(2);
    let (mut a, mut b) = (
        rings.enter().expect("a place"),
        rings.enter().expect("a place"),
    );
    assert!(rings.enter().is_none(), "there is room for two");
    let (mut of_a, mut of_b, mut of_c) = (Plain::default(), Plain::default(), Plain::default());
    for i in 0..14 {
        both(&mut rings, &mut a, &mut of_a, i + 1);
        both(&mut rings, &mut b, &mut of_b, 1000 - 7 * i);
        if i % 3 == 0 {
            both(&mut rings, &mut b, &mut of_b, 40_000 + i);
        }
    }
    assert_ne!(of_a.all, of_b.all[..14]);
    let place = a.written_down().0;
    rings.leave(a);
    let mut c = rings.enter().expect("the place of the first");
    assert_eq!(c.written_down().0, place);
    // Its first step reads nothing, though four values of the ended request lie in its cells.
    assert_eq!(
        plain(rings.step(&mut c, 5).expect("taken")),
        (None, None, 5)
    );
    of_c.step(5);
    for i in 0..9 {
        both(&mut rings, &mut c, &mut of_c, i);
        both(&mut rings, &mut b, &mut of_b, i * i);
    }
    assert_eq!(
        (of_a.all.len(), of_b.all.len(), of_c.all.len()),
        (14, 28, 10)
    );
}

/// The same sums as a Python program made them: `o[t] = (x[t] + 3 o[t-1] + 5 o[t-3]) mod 65521`.
#[test]
fn the_values_are_those_of_another_program() {
    let ran = |inputs: Vec<u32>| -> Vec<u32> {
        let mut rings = Rings::new(1);
        let mut q = rings.enter().expect("a place");
        inputs
            .into_iter()
            .map(|x| rings.step(&mut q, x).expect("taken").out)
            .collect()
    };
    assert_eq!(
        ran((1..15).collect()),
        [1, 5, 18, 63, 219, 753, 2581, 8846, 30312, 38330, 28189, 39576, 48307, 23796]
    );
    assert_eq!(
        ran((0..14).map(|i| 1000 - 7 * i).collect()),
        [
            1000, 3993, 12965, 44874, 24517, 8299, 53662, 22438, 44232, 8817, 8529, 51107, 1759,
            48831
        ]
    );
}

/// Two copies of one request at one place. The one that ran last goes on, and the other is refused:
/// the ring no longer has the steps that it names. So it is after the place was given to another
/// request. A refused step changes nothing for who has the place.
#[test]
fn a_request_that_the_ring_does_not_know_is_refused() {
    let mut rings = Rings::new(1);
    let (mut q, mut of_q, mut of_third) = (
        rings.enter().expect("a place"),
        Plain::default(),
        Plain::default(),
    );
    for x in 0..6 {
        both(&mut rings, &mut q, &mut of_q, x);
    }
    let mut copy = q.copy_that_may_fall_behind();
    rings.step(&mut copy, 9).expect("the ring has its steps");
    both(&mut rings, &mut q, &mut of_q, 7);
    // Both have written their seventh step into cell 2.
    let (wanted, held) = (copy.written_down().1[6], q.written_down().1[6]);
    assert_eq!(
        rings.step(&mut copy, 1),
        Err(RingRefusal::Stale {
            cell: 2,
            wanted,
            held
        })
    );
    both(&mut rings, &mut q, &mut of_q, 8);
    rings.leave(q);
    let mut third = rings.enter().expect("the same place");
    for x in 0..5 {
        both(&mut rings, &mut third, &mut of_third, x);
    }
    let held = third.written_down().1[2];
    assert_eq!(
        rings.step(&mut copy, 1),
        Err(RingRefusal::Stale {
            cell: 2,
            wanted,
            held
        })
    );
    assert_eq!(copy.written_down().1.len(), 7);
    both(&mut rings, &mut third, &mut of_third, 5);
}
