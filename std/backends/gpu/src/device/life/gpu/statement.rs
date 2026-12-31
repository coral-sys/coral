//! **What the rules refuse and what they allow**, each shown on a log or a start that is written
//! out. Without the first half the rules might refuse nothing; without the second they might allow
//! nothing, and every theorem about them would hold for that reason alone.
#![allow(
    clippy::vec_init_then_push,
    reason = "the proofs say what a list has after a push"
)]
use super::super::join_gate::GroupStart;
use super::*;
use coral_driver_ffi::gpu::RankOf;

verus! {

/// **Refused: a teardown before the last wait.** Work was handed over after the wait that the free
/// rests on.
proof fn lemma_a_free_without_a_rest_is_refused()
    ensures
        !keeps_rules(
            seq![
                DeviceAct::Granted,
                DeviceAct::Handed,
                DeviceAct::Rested,
                DeviceAct::Granted,
                DeviceAct::Handed,
                DeviceAct::Freed,
            ],
        ),
        !keeps_rules(seq![DeviceAct::Granted, DeviceAct::Handed, DeviceAct::Freed]),
{
    reveal(none_handed);
    let l = seq![
        DeviceAct::Granted,
        DeviceAct::Handed,
        DeviceAct::Rested,
        DeviceAct::Granted,
        DeviceAct::Handed,
        DeviceAct::Freed,
    ];
    let s = seq![DeviceAct::Granted, DeviceAct::Handed, DeviceAct::Freed];
    reveal(frees_at_rest);
    assert(frees(l[5]) && l[4] is Handed);
    if at_rest(l, 5) {
        let j = choose|j: int| 0 <= j < 5 && (#[trigger] l[j]) is Rested && none_handed(l, j, 5);
        assert(j == 2);
    }
    assert(frees(s[2]));
    if at_rest(s, 2) {
        let j = choose|j: int| 0 <= j < 2 && (#[trigger] s[j]) is Rested && none_handed(s, j, 2);
    }
}

/// **Refused: a stream that goes on after a failure**: after lost work, after the device was given
/// up, and after the session's aborts began.
proof fn lemma_a_call_after_a_failure_is_refused(why: DeviceAct)
    requires
        why is Lost || why is GaveUp || why is Began,
    ensures
        !keeps_rules(seq![DeviceAct::Granted, why, DeviceAct::Granted]),
{
    let l = seq![DeviceAct::Granted, why, DeviceAct::Granted];
    reveal(grants_nothing_after_a_failure);
    assert(l[2] is Granted && l[1] == why);
    assert(same_session(l, 1, 2));
    assert(stopped(l, 2));
}

/// **Refused: a new session mends lost work.** It lets the flag of an abort down, and nothing else.
proof fn lemma_a_new_session_mends_no_loss()
    ensures
        !keeps_rules(seq![DeviceAct::Lost, DeviceAct::Entered, DeviceAct::Granted]),
{
    let l = seq![DeviceAct::Lost, DeviceAct::Entered, DeviceAct::Granted];
    reveal(grants_nothing_after_a_failure);
    assert(l[2] is Granted && l[0] is Lost);
    assert(stopped(l, 2));
}

/// **Refused: a communicator that ends under a live graph**, and one that ends after a capture
/// whose end failed.
proof fn lemma_an_end_under_a_graph_is_refused()
    ensures
        !keeps_rules(
            seq![DeviceAct::Made { graph: 0, comms: seq![7u64] }, DeviceAct::Ended { comm: 7 }],
        ),
        !keeps_rules(
            seq![
                DeviceAct::Pinned { comms: seq![7u64] },
                DeviceAct::Rested,
                DeviceAct::Ended { comm: 7 },
            ],
        ),
{
    reveal(unheld);
    reveal(unmade_since);
    let l = seq![DeviceAct::Made { graph: 0, comms: seq![7u64] }, DeviceAct::Ended { comm: 7 }];
    let p = seq![
        DeviceAct::Pinned { comms: seq![7u64] },
        DeviceAct::Rested,
        DeviceAct::Ended { comm: 7 },
    ];
    reveal(ends_no_held_communicator);
    assert(seq![7u64][0] == 7);
    assert(l[1] == DeviceAct::Ended { comm: 7 } && holds_until(l, 0, 1, 7));
    assert(p[2] == DeviceAct::Ended { comm: 7 } && holds_until(p, 0, 2, 7));
}

/// **Refused: a wait that counts as a rest while copies wait to be handed over.** They were let
/// through before, so nothing stops them after the free.
proof fn lemma_a_rest_with_copies_waiting_is_refused()
    ensures
        !keeps_rules(
            seq![
                DeviceAct::Granted,
                DeviceAct::Gathered,
                DeviceAct::Rested,
                DeviceAct::Freed,
                DeviceAct::Sent,
            ],
        ),
{
    let l = seq![
        DeviceAct::Granted,
        DeviceAct::Gathered,
        DeviceAct::Rested,
        DeviceAct::Freed,
        DeviceAct::Sent,
    ];
    reveal(rests_with_nothing_gathered);
    reveal_with_fuel(copies_wait, 3);
    let before = l.take(2);
    assert(before.last() is Gathered);
    assert(copies_wait(before));
    assert(l[2] is Rested);
}

/// **Refused: a collective that nobody let through outside a capture**, before the first one opens
/// and after the last one ended.
proof fn lemma_a_collective_outside_a_capture_is_refused()
    ensures
        !keeps_rules(seq![DeviceAct::Granted, DeviceAct::Collected]),
        !keeps_rules(
            seq![DeviceAct::Granted, DeviceAct::Opened, DeviceAct::Shut, DeviceAct::Collected],
        ),
{
    reveal(collects_in_a_capture);
    let l = seq![DeviceAct::Granted, DeviceAct::Collected];
    let before = l.take(1);
    assert(before.last() is Granted && before.drop_last().len() == 0);
    assert(!in_capture(before.drop_last()));
    assert(!in_capture(before));
    assert(l[1] is Collected);
    let l = seq![DeviceAct::Granted, DeviceAct::Opened, DeviceAct::Shut, DeviceAct::Collected];
    let before = l.take(3);
    assert(before.last() is Shut);
    assert(!in_capture(before));
    assert(l[3] is Collected);
}

/// **Refused: an end that is made twice.**
proof fn lemma_a_second_end_is_refused()
    ensures
        !keeps_rules(seq![DeviceAct::Ended { comm: 0 }, DeviceAct::Ended { comm: 0 }]),
{
    let l = seq![DeviceAct::Ended { comm: 0 }, DeviceAct::Ended { comm: 0 }];
    reveal(ends_each_once);
    assert(l[0] is Ended && l[1] == l[0]);
}

/// What one take gives.
type Taken<G> = Option<(G, Ghost<nat>)>;

/// **Refused: a join that is taken twice.** Whoever takes what a call gave gets another one each
/// time: no two takes give the same.
fn a_second_take_gives_another<G>(s: &mut GroupStart<G>, at: RankOf) -> (r: (Taken<G>, Taken<G>))
    requires
        old(s).inv(),
    ensures
        r.0 matches Some(a) ==> (r.1 matches Some(b) ==> a.1@ != b.1@),
{
    let a = s.take_gave(at);
    let b = s.take_gave(at);
    (a, b)
}

/// **Refused: a gate of a start in which a rank was refused**, however many are ready.
fn a_refused_start_passes_no_gate<G>(s: &mut GroupStart<G>, at: RankOf) -> (r: bool)
    ensures
        !r,
{
    s.refuse();
    s.is_ready(at);
    s.all_ready(at.nranks) || s.all_have(at.nranks)
}

/// The first acts of an honest run: a launch, a gathered copy that is handed over, a capture on a
/// communicator, and a replay.
spec fn first_acts() -> Seq<DeviceAct> {
    seq![
        DeviceAct::Granted,
        DeviceAct::Handed,
        DeviceAct::Granted,
        DeviceAct::Gathered,
        DeviceAct::Sent,
        DeviceAct::Granted,
        DeviceAct::Opened,
        DeviceAct::Collected,
        DeviceAct::Made { graph: 0, comms: seq![0u64] },
        DeviceAct::Granted,
        DeviceAct::Handed,
    ]
}

/// GPU `gpu` after `first_acts`: communicator 0 is open, and graph 0 alone may hold it.
spec fn after_the_replay(l: Life, gpu: u64) -> bool {
    &&& l.gpu() == gpu && l.log() == first_acts() && !l.failed() && !l.waits()
    &&& l.comms().ended() == seq![false]
    &&& forall|c: u64| !#[trigger] l.graphs().pins(c)
    &&& forall|graph: u64, cs: Seq<u64>| #[trigger]
        l.graphs().lives(graph, cs) <==> graph == 0 && cs == seq![0u64]
}

/// **Allowed: the first half of an honest run.** Gives the communicator and the graph too.
fn a_run_with_a_replay(gpu: u64) -> (r: (Life, u64, u64))
    ensures
        after_the_replay(r.0, gpu) && r.1 == 0 && r.2 == 0,
{
    let down = AbortFlags { session: false, group: false };
    let mut l = Life::new(gpu);
    let c = l.joined();
    let _launch = l.may_submit(&down);
    l.handed();
    let _copy = l.may_submit(&down);
    l.gathered();
    l.sent();
    let _capture = l.may_submit(&down);
    l.capture_opened();
    l.collected();
    let mut comms: Vec<u64> = Vec::new();
    comms.push(c);
    assert(comms@ =~= seq![0u64]);
    let g = l.graph_made(comms);
    let _replay = l.may_submit(&down);
    l.handed();
    assert(l.log() =~= first_acts());
    assert(l.comms().ended() =~= seq![false]);
    (l, c, g)
}

/// **Allowed: an honest run to its end**, by the calls themselves: what `first_acts` says, then a
/// wait, memory given back, the graph's destruction, the communicator's end, and a close that frees
/// everything. `first` and `last` are the two waits. So no guard here refuses all.
fn an_honest_run(
    gpu: u64,
    Tracked(first): Tracked<WaitedOk>,
    Tracked(last): Tracked<WaitedOk>,
) -> (r: (Life, Plan))
    requires
        first.gpu() == gpu && first.at() == 11,
        last.gpu() == gpu && last.at() == 16,
    ensures
        r.1 is Teardown,
        r.0.log() == first_acts() + seq![
            DeviceAct::Rested,
            DeviceAct::Freed,
            DeviceAct::Rested,
            DeviceAct::Unmade { graph: 0 },
            DeviceAct::Ended { comm: 0 },
            DeviceAct::Rested,
            DeviceAct::Freed,
        ],
{
    proof {
        reveal(Graphs::holds);
    }
    let (mut l, c, g) = a_run_with_a_replay(gpu);
    let _q = l.rested(Tracked(first));
    l.freed(Tracked(_q.borrow()));
    assert(l.graphs().lives(0, seq![0u64]));
    let _live = l.graph_unmade(g);
    assert(_live && !l.holds(0));
    let _ended = l.ends(c, AbortSeen::EndedOk);
    assert(_ended && l.log().len() == 16);
    let _q = l.rested(Tracked(last));
    let plan = l.close_plan(false);
    l.freed(Tracked(_q.borrow()));
    assert(l.log() =~= first_acts() + seq![
        DeviceAct::Rested,
        DeviceAct::Freed,
        DeviceAct::Rested,
        DeviceAct::Unmade { graph: 0 },
        DeviceAct::Ended { comm: 0 },
        DeviceAct::Rested,
        DeviceAct::Freed,
    ]);
    (l, plan)
}

} // verus!
