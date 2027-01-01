//! **Two steps under way**, as a session has them that takes the words of a step on the chips for
//! the next one: `KEEP` stands for a step, and its pages for the words that each step takes for
//! good and gives back in their place.
use super::*;

/// A session whose device lets `launches` run at once.
fn session(launches: usize) -> Session {
    let control = Control::default();
    let programs = vec![keep(ElementWire::U16), next()];
    let by = opener_by(programs, &control, Duration::from_secs(600), launches);
    let device = open(by).unwrap_or_else(|e| panic!("{:?}", e.file));
    assert_eq!(control.calls(), ["load"; 2]);
    Session { device, control }
}

/// How many launches and reads were begun.
fn begun(s: &Session) -> usize {
    s.control.shared().begun
}

/// **A launch takes for good the words of one that still runs, while the host's read of these very
/// words is open**, and so does the next. Nobody waits. Each read gives the words of its own step,
/// the older one while the later step still runs.
#[test]
fn a_step_takes_the_words_of_one_under_way_while_the_host_reads_them() {
    let mut s = session(4);
    let [words, numbers, copy] = [(); 3].map(|()| s.alloc(16));
    s.control.shared().ends = Ends::Never;
    let mut reads = Vec::new();
    let mut read_at = Vec::new();
    for step in 1..=3 {
        s.upload(numbers, &[step; 16]).expect("the step's input");
        s.launch(KEEP, &[words, numbers, copy]).expect("a step");
        // Its words, before the next step takes them away.
        reads.push([0, 8].map(|half| s.read_ticket(words + half, 8).expect("a read")));
        read_at.push(begun(&s));
    }
    let calls = s.control.calls();
    assert_eq!(calls.iter().filter(|c| *c == "execute").count(), 3);
    assert!(!calls.contains(&"wait".to_string()), "{calls:?}");
    assert_eq!(s.device.story.ask().steps_in_flight(), 3);

    for (step, (own, over)) in (1..=3).zip(reads.into_iter().zip(read_at)) {
        let early = s.device.host_query(&own[1]).expect("an answer");
        assert!(early.is_none(), "step {step} still runs");
        s.control.shared().over = over;
        let own = own.map(|half| s.bytes_of(half).expect("the words"));
        assert_eq!(own.concat(), pages_after(step), "the words of step {step}");
        let later = s.device.story.ask().steps_in_flight();
        assert_eq!(later, 3 - usize::from(step), "the later steps still run");
    }
    s.control.shared().ends = Ends::Well;
    assert_eq!(s.both(words, 16), Ok(pages_after(3)));
}

/// **A step that failed takes the one with it that was given its words**: neither is told over, and
/// no word of the later one is given out.
#[test]
fn a_step_that_was_given_the_words_of_a_failed_one_is_never_over() {
    let mut s = session(4);
    let [words, numbers, copy] = [(); 3].map(|()| s.alloc(16));
    s.upload(numbers, &[1; 16]).expect("the input");
    s.launch(KEEP, &[words, numbers, copy]).expect("a step");
    s.launch(KEEP, &[words, numbers, copy]).expect("the next");
    let read = s.read_ticket(words, 8).expect("a read of its words");
    s.control.shared().failed = Some(0);
    assert!(s.bytes_of(read).is_err());
    assert!(s.launch(KEEP, &[words, numbers, copy]).is_err());
    s.device.abandon();
}

/// **Four launches run at once and the fifth waits**: for the oldest alone, and then it goes. It is
/// late, and not refused, when the oldest does not end in time.
#[test]
fn the_fifth_launch_waits_for_the_oldest_and_goes() {
    let mut s = session(4);
    let [words, numbers, copy] = [(); 3].map(|()| s.alloc(16));
    s.upload(numbers, &[1; 16]).expect("the input");
    s.control.shared().ends = Ends::Never;
    for _ in 0..4 {
        s.launch(KEEP, &[words, numbers, copy]).expect("a launch");
    }
    let calls = s.control.calls();
    assert!(!calls.contains(&"wait".to_string()), "{calls:?}");
    assert_eq!(s.device.story.ask().steps_in_flight(), 4);

    s.control.shared().over = 1;
    s.launch(KEEP, &[words, numbers, copy]).expect("the fifth");
    assert_eq!(s.control.calls(), ["wait", "execute"]);
    assert_eq!(s.device.story.ask().steps_in_flight(), 4);

    let late = s.launch(KEEP, &[words, numbers, copy]).map(|_| ());
    assert_eq!(late.expect_err("late").kind, FaultKind::MaybeEnqueued);
    s.device.abandon();
}
