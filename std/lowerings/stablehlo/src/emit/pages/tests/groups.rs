//! An attention in which the rows of a picture see all of it: by plain operations, and by the
//! pinned kernel that takes the ends of the groups. The kernel does not run here: what is asked of
//! it is which call is written, with which operands.
use super::*;
use crate::calls::believed::grouped::{GROUP, RUNS_MORE};

/// The divisor of the scores.
const DIVISOR: u64 = 168;

/// The end of what each row sees, counted from the first position that its request lists. Rows 1
/// and 2 are one picture, at positions 4 and 5 of request 1, and rows 6 to 8 are one at 5 to 7 of
/// request 3. Row 0, of request 0, ends where the first picture does and is none of its rows.
const HIGH: [f64; ROWS] = [6.0, 6.0, 6.0, 7.0, 1.0, 5.0, 8.0, 8.0, 8.0, 9.0, 0.0, 0.0];

/// The same as the program is given it, counted from the request's first position: two pages of
/// request 2 have left, so its one row, at the first place listed, has the number of request 3's
/// last, which is eight places further on.
fn given_high() -> Vec<f64> {
    let mut all = HIGH.to_vec();
    all[4] += 8.0;
    assert_eq!(all[4], all[9]);
    all
}

/// The places that a row sees: up to the last of its picture, and from the first of the last
/// `window` positions up to its own.
fn sees(window: u64, high: [f64; ROWS]) -> impl Fn(usize, usize) -> Vec<usize> {
    move |r, own| {
        let rows = STEP.rows();
        let t = rows.iter().position(|x| *x == (r, own)).expect("a row");
        let least = match window {
            0 => 0,
            n => (own + 1).saturating_sub(n as usize),
        };
        (least..high[t] as usize)
            .map(|j| STEP.place(r, j))
            .collect()
    }
}

fn words(z: Heads, window: u64) -> Vec<u64> {
    let mut words = z.words().to_vec();
    (words[4], words[5]) = (if window > 0 { 2 } else { 1 }, window);
    words.push(DIVISOR);
    words
}

/// Pictures of at least `rows` rows, whose ends are argument 5.
fn pictures(rows: u64) -> Option<Pictures> {
    let high = Val(5);
    Some(Pictures { high, rows })
}

fn over() -> KeyValuePages {
    KeyValuePages {
        high: pictures(3),
        ..OVER
    }
}

fn arrays(z: Heads) -> Vec<ProgramArrayWire> {
    let mut all = z.arrays();
    all.push(array(Element::I32, &[ROWS as u64]));
    all
}

#[test]
fn a_row_of_a_picture_sees_all_of_it() {
    for z in [heads(Element::Bf16, 4, 2), heads(Element::F32, 4, 1)] {
        for window in [0, 3, 5] {
            let none = crate::calls::plain();
            let m = module(&arrays(z), false, |b| {
                Ok(vec![attend(b, &words(z, window), Val(1), over(), &none)?.0])
            });
            let sees = sees(window, HIGH);
            let rows = STEP.rows();
            let seen: Vec<usize> = rows.iter().flat_map(|(r, own)| sees(*r, *own)).collect();
            let [pages, lens, starts] = STEP.tables();
            let given = [
                z.pool(&seen),
                z.queries(rows.len()),
                pages,
                lens,
                starts,
                given_high(),
            ];
            let wanted = z.attended_over(&STEP, DIVISOR as f64, sees, |g| g);
            write_case(
                &format!("attend-groups-{window}-{}", z.name()),
                &m.expect("fits"),
                &given.map(|x| vec![x]),
                &[vec![wanted]],
                z.tolerance(),
            );
        }
    }
}

/// The faults that these cases are there for: a picture's rows that see up to their own position
/// alone, and a window that ends with the picture and not with the row.
#[test]
fn each_fault_of_a_group_is_far_past_the_tolerance() {
    let z = heads(Element::Bf16, 4, 2);
    let by = DIVISOR as f64;
    let right = z.attended_over(&STEP, by, sees(3, HIGH), |g| g);
    let mut alone = HIGH;
    for (t, (_, own)) in STEP.rows().into_iter().enumerate() {
        alone[t] = own as f64 + 1.0;
    }
    let from_the_end = |r: usize, own: usize| {
        let all = sees(0, HIGH)(r, own);
        all[all.len().saturating_sub(3)..].to_vec()
    };
    let faults = [
        z.attended_over(&STEP, by, sees(3, alone), |g| g),
        z.attended_over(&STEP, by, from_the_end, |g| g),
    ];
    for wrong in faults {
        let off = right.iter().zip(&wrong);
        let off = off.map(|(a, b)| (a - b).abs() / a.abs().max(1.0));
        let past = off.filter(|o| o.is_finite()).fold(0.0, f64::max) / z.tolerance();
        assert!(past > 10.0, "{past}");
    }
}

/// The kernel for it is taken with the ends as its last argument. Where the list has none, the text
/// is refused by that kernel's name, and no other kernel is taken.
#[test]
fn the_kernel_for_groups_is_given_their_ends() {
    let z = heads(Element::Bf16, 4, 2);
    let ty = |element, shape: &[u64]| Type {
        element,
        shape: shape.to_vec(),
    };
    let row = ty(Element::Bf16, &[12, 4, 6]);
    let ints = |shape: &[u64]| ty(Element::I32, shape);
    let pool = ty(Element::U16, &[10, 4, 2, 2, 6]);
    let mut inputs = vec![row.clone(), pool, ints(&[6, 3]), ints(&[6]), ints(&[7])];
    let constants = [
        ("score_scale_squared", 1, DIVISOR),
        ("window", 5, 1),
        ("keys_before_values", 1, 1),
    ];
    let calls_of = |role: CallRole, inputs: &[Type]| {
        let own = constants.iter().map(|(n, a, b)| (n.to_string(), *a, *b));
        let call = PinnedCall {
            role,
            constants: own.collect(),
            ..kernel(inputs.to_vec(), vec![row.clone()])
        };
        let calls = PinnedCalls::of(Generation::V5e, vec![call]);
        let m = module(&arrays(z), false, |b| {
            Ok(vec![attend(b, &words(z, 5), Val(1), over(), &calls)?.0])
        });
        match m {
            Ok(m) => Ok(m.calls.len()),
            Err(EmitError::NoKernel { role, .. }) => Err(role),
            Err(why) => panic!("{why:?}"),
        }
    };
    let none = Err(CallRole::AttendRunsRead);
    assert_eq!(calls_of(CallRole::AttendPagedRead, &inputs), none);
    inputs.push(ints(&[12]));
    assert_eq!(calls_of(CallRole::AttendRunsRead, &inputs), Ok(1));
    assert_eq!(calls_of(CallRole::AttendPagedRead, &inputs), none);
}

/// **A step with a picture never stores and reads in one call**, though the list of v6e has a
/// kernel that does so for just its window's store: that kernel lets no row see behind itself. Its
/// rows go to the kernel for groups, and without that one the text is refused by its name.
#[test]
fn a_picture_is_never_read_by_the_call_that_stores() {
    let (rows, requests, listed) = (512, 64, 32);
    let words = [1, 4, 2, 128, 2, 1_024, 0, 0, DIVISOR];
    let given = [
        array(Element::U16, &[1_408, 128, 2, 2, 128]),
        array(Element::Bf16, &[rows, 4 * 128]),
        array(Element::I32, &[requests, listed]),
        array(Element::I32, &[requests]),
        array(Element::I32, &[requests + 1]),
        array(Element::I32, &[rows]),
    ];
    let list = crate::calls::pinned(Generation::V6e);
    let without = list
        .all()
        .iter()
        .filter(|c| c.role != CallRole::AttendRunsRead);
    let without = PinnedCalls::of(Generation::V6e, without.cloned().collect());
    let called = |high: Option<Pictures>, calls: &PinnedCalls| {
        let over = KeyValuePages { high, ..OVER };
        let m = module(&given, false, |b| {
            // The kernel that stores too stands ready for these arrays.
            let one = storing_call(b, &words, (rows, Val(0)), [requests, listed], calls)?;
            assert!(one.is_some_and(|c| c.role == CallRole::AttendPaged));
            Ok(vec![attend(b, &words, Val(1), over, calls)?.0])
        });
        match m {
            Ok(m) => Ok(m.calls.iter().map(|c| c.role).collect::<Vec<_>>()),
            Err(EmitError::NoKernel { role, .. }) => Err(role),
            Err(why) => panic!("{why:?}"),
        }
    };
    let own = CallRole::AttendRunsRead;
    assert_eq!(called(pictures(GROUP), &list), Ok(vec![own]));
    assert_eq!(called(pictures(GROUP), &without), Err(own));
    assert_eq!(called(None, &list), Ok(vec![CallRole::AttendPagedRead]));
}

/// What the attention of a step of `rows` rows says, whose pictures have at least `one` row: by the
/// listed kernel of 512 rows, or that one as if it were for so many.
fn by_the_listed(rows: u64, one: u64) -> Result<usize, EmitError> {
    let (requests, listed) = (64, 32);
    let words = [1, 4, 2, 128, 2, 1_024, 0, 0, DIVISOR];
    let given = [
        array(Element::U16, &[1_408, 128, 2, 2, 128]),
        array(Element::Bf16, &[rows, 4 * 128]),
        array(Element::I32, &[requests, listed]),
        array(Element::I32, &[requests]),
        array(Element::I32, &[requests + 1]),
        array(Element::I32, &[rows]),
    ];
    let list = crate::calls::pinned(Generation::V6e);
    let own = |c: &&PinnedCall| c.role == CallRole::AttendRunsRead && c.inputs[0].shape[0] == 512;
    let as_if = |c: &PinnedCall| {
        let mut c = c.clone();
        for t in c.inputs.iter_mut().chain(&mut c.outputs) {
            if t.shape[0] == 512 {
                t.shape[0] = rows;
            }
        }
        c
    };
    let calls: Vec<PinnedCall> = list.all().iter().filter(own).map(as_if).collect();
    assert_eq!(calls.len(), 2, "both stores");
    let calls = PinnedCalls::of(Generation::V6e, calls);
    let high = pictures(one);
    let over = KeyValuePages { high, ..OVER };
    let m = module(&given, false, |b| {
        Ok(vec![attend(b, &words, Val(1), over, &calls)?.0])
    });
    m.map(|m| m.calls.len())
}

/// **No text is written for a step that may have more runs of rows than its kernel has places
/// for**: rows of such a step would come back without an answer. A step of 1,280 rows may have five
/// pictures of 256, so ten runs beside one a request, and there are places for eight.
#[test]
fn a_step_with_more_pictures_than_the_kernel_has_room_for_is_refused() {
    let refused = |rows, one| match by_the_listed(rows, one) {
        Err(EmitError::Shape { at: "attend", why }) => why.contains("places for runs"),
        Ok(calls) => {
            assert_eq!(calls, 1);
            false
        }
        Err(why) => panic!("{why:?}"),
    };
    assert_eq!((GROUP, RUNS_MORE), (256, 8));
    for rows in [512, 1_024, 1_279] {
        assert!(!refused(rows, GROUP), "{rows} rows");
    }
    assert!(refused(1_280, GROUP));
    // The size of a picture is the contract's: with smaller ones there may be more of them.
    assert!(!refused(512, 128) && refused(1_024, 128));
    assert!(refused(512, 0));
}
