//! Occurrences from content: a recording whose driver named none is cut into records by the plans'
//! event lists, and the order premises are then evaluated on the occurrences the plans give.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "test target: helpers fail the test loudly"
)]
use coral_premise_checker::matching::{
    match_records, match_records_with, named, Expect, RowEvent, PlanList,
};
use coral_premise_checker::mirrors::{complete_upto, evaluate, PremiseRun};
use coral_premise_checker::recording::{
    BackendCall, CallSpan, Ended, NamedParts, Recording, SubmitCall, Work,
};

const DEV: u64 = 1;

/// A recording of the driver's calls: a launch of `kernel` packs, then submits; an upload submits.
#[derive(Default)]
struct Driver(Recording);

impl Driver {
    fn submit(&mut self, work: Work, waits: Vec<u64>) -> u64 {
        let ticket = self.0.ticket();
        let s = SubmitCall {
            at: vec![],
            stream: 0,
            work,
            waits,
            record: true,
            ticket: Some(ticket),
            ended: Ended::Ok,
        };
        self.0.calls.push(BackendCall::Submit(s));
        ticket
    }

    fn launch(&mut self, kernel: u64, waits: Vec<u64>) -> u64 {
        let packed = self.0.calls.len();
        let launches = vec![(kernel, DEV, 0)];
        self.0.calls.push(BackendCall::Pack {
            bases: vec![(0, DEV, 0x10_0000)],
            params: vec![],
            launches,
            names: NamedParts {
                buffers: vec![0],
                params: vec![],
            },
            ok: true,
        });
        self.submit(Work::Launch { packed }, waits)
    }

    /// The host waits for a ticket and gets its completion.
    fn wait(&mut self, ticket: u64) {
        self.0
            .calls
            .push(BackendCall::HostWait { ticket, done: true });
    }

    fn upload(&mut self) -> u64 {
        let span = |device, base| CallSpan {
            device,
            base,
            len: 8,
        };
        // A slot of its own each time: no slot is used again before its upload's completion is
        // seen.
        let slot = span(0, 0x1000 + 0x100 * self.0.calls.len() as u64);
        self.submit(
            Work::Upload {
                slot,
                bytes: vec![0; 8],
                dst: span(DEV, 0x10_0000),
            },
            vec![],
        )
    }
}

/// The memory that every launch's one buffer and every upload lies in.
fn given() -> Vec<CallSpan> {
    vec![CallSpan {
        device: DEV,
        base: 0x10_0000,
        len: 0x100,
    }]
}

/// Plan 0: an upload, then kernels 7 and 8. Plan 1 (a table update): kernel 9.
fn plans() -> Vec<PlanList> {
    let e = |unit, expect| RowEvent {
        unit,
        local: 0,
        expect,
        copies: None,
    };
    vec![
        PlanList {
            plan: 0,
            events: vec![
                e(0, Expect::Upload(Some(8))),
                e(1, Expect::Launch(vec![(7, DEV, 0)])),
                e(2, Expect::Launch(vec![(8, DEV, 0)])),
            ],
        },
        PlanList {
            plan: 1,
            events: vec![e(0, Expect::Launch(vec![(9, DEV, 0)]))],
        },
    ]
}

/// Two serving records with a table update between them; each record's second kernel waits on its
/// first.
fn session() -> Driver {
    let mut d = Driver::default();
    for r in 0..2 {
        d.upload();
        let a = d.launch(7, vec![]);
        let b = d.launch(8, vec![a]);
        d.wait(b);
        if r == 0 {
            let c = d.launch(9, vec![]);
            d.wait(c);
        }
    }
    d
}

#[test]
fn records_are_cut_by_the_plans_and_the_order_premises_are_evaluated() {
    let d = session();
    let m = match_records(&d.0, &plans(), 0);
    assert_eq!(m.finding, None);
    let plans_of: Vec<usize> = m.records.iter().map(|r| r.0).collect();
    assert_eq!(plans_of, [0, 1, 0]);
    let mut run = PremiseRun::of(&[(DEV, &named(&d.0, &m))], vec![0]).expect("the run");
    run.given = given();
    run.records = m.record_calls(DEV);
    m.bind_launches(&plans(), &mut run);
    let report = evaluate(&run);
    assert_eq!(report.failed, vec![]);
    // The driver makes no saw call.
    assert_eq!(
        report.skipped.iter().map(|s| s.0).collect::<Vec<_>>(),
        ["seen_upto"]
    );
    assert!(report.held.contains(&"run_is_built") && run.launches.len() == 5);
    assert!(report.held.contains(&"logs_ordered") && report.held.contains(&"fences_forward"));
    assert!(report.held.contains(&"invocations_complete"));
    println!("{}", report.line());
}

#[test]
fn a_record_never_seen_complete_ends_the_records_seen_complete() {
    let mut d = session();
    d.upload();
    let a = d.launch(7, vec![]);
    d.wait(a);
    d.launch(8, vec![a]);
    let m = match_records(&d.0, &plans(), 0);
    assert_eq!(m.finding, None);
    let mut run = PremiseRun::of(&[(DEV, &named(&d.0, &m))], vec![0]).expect("the run");
    run.given = given();
    run.records = m.record_calls(DEV);
    // Records 0 to 2 were seen complete and record 3's last launch never was:
    // `invocations_complete` holds up to record 2.
    assert_eq!(complete_upto(&run), 3);
    assert!(evaluate(&run).held.contains(&"invocations_complete"));
}

#[test]
fn without_records_records_complete_is_not_evaluated() {
    let d = session();
    let m = match_records(&d.0, &plans(), 0);
    let mut run = PremiseRun::of(&[(DEV, &named(&d.0, &m))], vec![0]).expect("the run");
    run.given = given();
    let skipped: Vec<&str> = evaluate(&run).skipped.iter().map(|(n, _)| *n).collect();
    assert_eq!(
        skipped,
        [
            "host_buffers_ordered",
            "host_buffer_one_writer",
            "writes_disjoint_from_fact",
            "uploads_staged",
            "invocations_complete",
            "seen_upto",
            "run_is_built"
        ]
    );
}

#[test]
fn kernels_in_another_order_than_the_plan_fit_no_plan() {
    let mut d = Driver::default();
    d.upload();
    d.launch(8, vec![]);
    d.launch(7, vec![]);
    let m = match_records(&d.0, &plans(), 0);
    assert!(
        m.finding
            .as_deref()
            .is_some_and(|f| f.contains("fit no plan")),
        "{:?}",
        m.finding
    );
    // It says where the closest plan is left: after the upload.
    assert!(
        m.finding
            .as_deref()
            .is_some_and(|f| f.contains("fits the first 1 of its")),
        "{:?}",
        m.finding
    );
}

#[test]
fn a_record_cut_short_at_the_end_is_partial() {
    let mut d = session();
    d.upload();
    d.launch(7, vec![]);
    let m = match_records(&d.0, &plans(), 0);
    assert_eq!((m.finding.as_deref(), m.records.len()), (None, 3));
    let p = m.partial.clone().expect("a record cut short");
    assert_eq!((p.k, p.plans, p.submitted), (3, vec![0], 2));
    // Its submissions have their occurrences: the run rebuilds.
    assert!(PremiseRun::of(&[(DEV, &named(&d.0, &m))], vec![0]).is_ok());
}

#[test]
fn a_record_cut_short_in_the_middle_fits_no_plan() {
    let mut d = Driver::default();
    d.upload();
    d.launch(7, vec![]);
    d.launch(9, vec![]);
    let m = match_records(&d.0, &plans(), 0);
    assert!(
        m.finding
            .as_deref()
            .is_some_and(|f| f.starts_with("record 0:")),
        "{:?}",
        m.finding
    );
}

#[test]
fn a_host_copy_fits_an_upload_and_a_read_back() {
    let e = |unit, expect| RowEvent {
        unit,
        local: 0,
        expect,
        copies: None,
    };
    let copies = vec![PlanList {
        plan: 0,
        events: vec![
            e(0, Expect::HostCopy),
            e(1, Expect::Launch(vec![(7, DEV, 0)])),
        ],
    }];
    let mut d = Driver::default();
    d.upload();
    d.launch(7, vec![]);
    let m = match_records(&d.0, &copies, 0);
    assert_eq!((m.finding, m.records.len()), (None, 1));
}

#[test]
fn two_classes_with_the_same_kernels_differ_by_their_frames() {
    // Plan 2 has plan 0's events; only the frame tells them apart (here: no frame fits plan 2).
    let mut lists = plans();
    lists.push(PlanList {
        plan: 2,
        events: lists[0].events.clone(),
    });
    let d = session();
    assert!(match_records(&d.0, &lists, 0)
        .finding
        .as_deref()
        .is_some_and(|f| f.contains("fit plans [0, 2]")));
    let m = match_records_with(&d.0, &lists, 0, &|q, _, _| q != 2);
    assert_eq!(m.finding, None);
    assert_eq!(m.records.iter().map(|r| r.0).collect::<Vec<_>>(), [0, 1, 0]);
}

#[test]
fn a_plan_that_is_a_prefix_of_another_leaves_the_longer_taken_and_marked() {
    // Plan 3 is one upload, a prefix of plan 0: at a record of plan 0 both fit.
    let mut lists = plans();
    lists.push(PlanList {
        plan: 3,
        events: vec![RowEvent {
            unit: 0,
            local: 0,
            expect: Expect::Upload(Some(8)),
            copies: None,
        }],
    });
    let d = session();
    let m = match_records(&d.0, &lists, 0);
    assert_eq!(m.finding, None);
    assert_eq!(m.records.iter().map(|r| r.0).collect::<Vec<_>>(), [0, 1, 0]);
    assert_eq!(m.ambiguous.iter().map(|a| a.0).collect::<Vec<_>>(), [0, 2]);
}

#[test]
fn two_uploads_in_one_record_are_ambiguous() {
    let e = |unit, expect| RowEvent {
        unit,
        local: 0,
        expect,
        copies: None,
    };
    let two = vec![PlanList {
        plan: 0,
        events: vec![e(0, Expect::Upload(Some(8))), e(1, Expect::Upload(Some(8)))],
    }];
    let mut d = Driver::default();
    d.upload();
    d.upload();
    let m = match_records(&d.0, &two, 0);
    assert_eq!(m.finding, None);
    assert_eq!(m.ambiguous.iter().map(|a| a.0).collect::<Vec<_>>(), [0]);
}

/// A graph of the launches of `kernels`, captured before the records: its number and its pack
/// calls.
type Graph = (u64, Vec<usize>);

impl Driver {
    fn capture(&mut self, kernels: &[u64]) -> Graph {
        let first = self.0.calls.len();
        for k in kernels {
            let launches = vec![(*k, DEV, 0)];
            self.0.calls.push(BackendCall::Pack {
                bases: vec![(0, DEV, 0x10_0000)],
                params: vec![],
                launches,
                names: NamedParts {
                    buffers: vec![0],
                    params: vec![],
                },
                ok: true,
            });
        }
        let (graph, packed) = (
            self.0.graph(),
            (first..first + kernels.len()).collect::<Vec<_>>(),
        );
        self.0.calls.push(BackendCall::Capture {
            graph: Some(graph),
            packed: packed[..].into(),
        });
        (graph, packed)
    }

    fn replay(&mut self, g: &Graph) -> u64 {
        self.submit(
            Work::Replay {
                graph: g.0,
                packed: g.1[..].into(),
            },
            vec![],
        )
    }
}

/// The run of `d` cut into records by the plans; the premises that fail are named.
fn judged(d: &Driver) -> (PremiseRun, Vec<(&'static str, String)>) {
    let m = match_records(&d.0, &plans(), 0);
    assert_eq!(m.finding, None);
    let mut run = PremiseRun::of(&[(DEV, &named(&d.0, &m))], vec![0]).expect("the run");
    run.given = given();
    run.records = m.record_calls(DEV);
    m.bind_launches(&plans(), &mut run);
    let failed = evaluate(&run).failed;
    (run, failed)
}

#[test]
fn a_replay_is_a_stretch_of_the_plan_s_launches() {
    let mut d = Driver::default();
    let (both, first) = (d.capture(&[7, 8]), d.capture(&[7]));
    d.upload();
    d.replay(&both);
    // A stretch may end before the plan's launches do.
    d.upload();
    d.replay(&first);
    d.launch(8, vec![]);
    let (run, failed) = judged(&d);
    assert_eq!(failed, vec![]);
    assert_eq!(
        run.launches.iter().map(|l| l.record).collect::<Vec<_>>(),
        [Some(0), Some(0), Some(1), Some(1)]
    );
    let entry = &run.logs.logs[&DEV][1];
    assert_eq!(
        entry.at.iter().map(|o| (o.k, o.unit)).collect::<Vec<_>>(),
        [(0, 1), (0, 2)]
    );
}

#[test]
fn a_graph_of_other_launches_is_refused_where_the_plan_lists_its_own() {
    for (kernels, says) in [
        (
            &[7, 9][..],
            "whose event 1 is [(9, 1, 0)], and the plan lists [(8, 1, 0)] there",
        ),
        (&[7][..], "which holds 1 events, and the plan lists 2 there"),
        (
            &[7, 8, 9][..],
            "which holds 3 events, and the plan lists 2 there",
        ),
        (&[][..], "which holds 0 events, and the plan lists 2 there"),
    ] {
        let mut d = Driver::default();
        let graph = d.capture(kernels);
        d.upload();
        d.replay(&graph);
        // The next record says that this one is over.
        d.upload();
        d.launch(7, vec![]);
        d.launch(8, vec![]);
        let (_, failed) = judged(&d);
        let why = failed
            .iter()
            .find(|f| f.0 == "replay_ok")
            .map(|f| f.1.as_str());
        assert!(
            why.is_some_and(|w| w.ends_with(says)),
            "{kernels:?}: {failed:?}"
        );
    }
}

#[test]
fn a_replay_of_two_records_or_before_its_upload_fits_no_plan() {
    // One graph with the launches of two records (two table updates).
    let mut d = Driver::default();
    let over = d.capture(&[9, 9]);
    d.replay(&over);
    let m = match_records(&d.0, &plans(), 0);
    assert!(
        m.finding
            .as_deref()
            .is_some_and(|f| f.contains("fit no plan")),
        "{:?}",
        m.finding
    );
    let mut d = Driver::default();
    let both = d.capture(&[7, 8]);
    d.replay(&both);
    d.upload();
    let m = match_records(&d.0, &plans(), 0);
    assert!(
        m.finding
            .as_deref()
            .is_some_and(|f| f.contains("fit no plan") && f.contains("a replay's")),
        "{m:?}"
    );
}

#[test]
fn a_graph_whose_frame_alone_is_wrong_fits_no_plan() {
    let mut d = Driver::default();
    let both = d.capture(&[7, 8]);
    d.upload();
    d.replay(&both);
    let m = match_records_with(&d.0, &plans(), 0, &|_, _, _| false);
    assert!(
        m.finding
            .as_deref()
            .is_some_and(|f| f.contains("its frame is not that plan's")),
        "{:?}",
        m.finding
    );
}
