//! **Held tokens are named by the logs** (`known_named`): every token a submission holds is of an
//! entry of its device's log, with that entry's number, and the call holds the same kind of token
//! for every occurrence of that entry. The runner shows it at each call from where its tickets and
//! evidence came from (each is an entry's own tokens, `lemma_entry_named`, and the logs only grow,
//! `lemma_known_named_grows`); then one more entry keeps the token rules (`lemma_tokens_one_more`).
//!
//! It builds the submitter's rules, so it reads only the logs and the session: it names none of the
//! six facts that rest on those rules (`device_respects_waits`, `completion_reports_truthful`,
//! `device_ran_logged_calls`, `device_trace_wf_ok`, `device_safe`, `device_ok`).
#[cfg(verus_keep_ghost)]
use coral_runtime_submission::tokens::{entry_dones, entry_tokens};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{is_host, Deployment};
use coral_spec::execution::memory::DeviceId;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use coral_spec::execution::run::{Run, Submission};
use coral_spec::execution::run::EventRef;
use vstd::prelude::*;

pub mod built_of;

verus! {

/// Every log of `logs0` is a beginning of the same device's log in `logs1`: the logs only grew.
#[verifier::opaque]
pub open spec fn logs_extended(
    logs0: IMap<DeviceId, SubmitLog>,
    logs1: IMap<DeviceId, SubmitLog>,
) -> bool {
    forall|x: DeviceId| #[trigger]
        logs0.contains_key(x) ==> logs1.contains_key(x) && logs0[x].is_prefix_of(logs1[x])
}

// ---------------------------------------------------------------- The token rules, one entry at a
// time
/// A token's session.
pub closed spec fn tok_sid(t: Know) -> SessionId {
    match t {
        Know::Submitted(s, _, _, _) => s,
        Know::Done(s, _, _, _) => s,
    }
}

/// A token's entry number.
pub closed spec fn tok_num(t: Know) -> nat {
    match t {
        Know::Submitted(_, n, _, _) => n,
        Know::Done(_, n, _, _) => n,
    }
}

/// A token's occurrence.
// verus-lint: allow(no-new-open-spec): one match; Sides reads a held token's occurrence through it
pub open spec fn tok_ref(t: Know) -> EventRef {
    match t {
        Know::Submitted(_, _, e, _) => e,
        Know::Done(_, _, e, _) => e,
    }
}

/// A token's device.
pub closed spec fn tok_dev(t: Know) -> DeviceId {
    match t {
        Know::Submitted(_, _, _, y) => y,
        Know::Done(_, _, _, y) => y,
    }
}

/// The same kind of token, of the same entry, for occurrence `e`.
pub closed spec fn tok_with(t: Know, e: EventRef) -> Know {
    match t {
        Know::Submitted(s, n, _, y) => Know::Submitted(s, n, e, y),
        Know::Done(s, n, _, y) => Know::Done(s, n, e, y),
    }
}

/// Token `t` is of entry `m` of its device's log in `logs`: that entry has its number and holds its
/// occurrence.
pub closed spec fn tok_of(logs: IMap<DeviceId, SubmitLog>, t: Know, m: int) -> bool {
    logs.contains_key(tok_dev(t)) && 0 <= m < logs[tok_dev(t)].len() && entry_num(
        logs[tok_dev(t)][m],
    ) == tok_num(t) && entry_has(logs[tok_dev(t)][m], tok_ref(t))
}

/// **The tokens `ks` a call holds are named by the logs**: each is of session `sid` and of an entry
/// of its device's log, and the call holds the same kind of token for every occurrence of that
/// entry.
#[verifier::opaque]
pub open spec fn known_named(
    logs: IMap<DeviceId, SubmitLog>,
    sid: SessionId,
    ks: ISet<Know>,
) -> bool {
    forall|t: Know| #[trigger]
        ks.contains(t) ==> tok_sid(t) == sid && exists|m: int| #[trigger]
            tok_of(logs, t, m) && forall|e: EventRef|
                entry_has(logs[tok_dev(t)][m], e) ==> #[trigger] ks.contains(tok_with(t, e))
}

/// Every entry that is not a `Saw` holds an occurrence (an `Op` its own, a replay its launches'),
/// and every token a `Saw` holds is of an earlier entry of the `Saw`'s own log (a device's own last
/// call it saw finish).
#[verifier::opaque]
pub open spec fn entries_hold(logs: IMap<DeviceId, SubmitLog>) -> bool {
    &&& forall|x: DeviceId, n: int|
        logs.contains_key(x) && 0 <= n < logs[x].len() && !((#[trigger] logs[x][n]) is Saw)
            ==> exists|f: EventRef| entry_has(logs[x][n], f)
    &&& forall|x: DeviceId, n: int, t: Know|
        logs.contains_key(x) && 0 <= n < logs[x].len() && (#[trigger] logs[x][n]) is Saw
            && #[trigger] entry_known(logs[x][n]).contains(t) ==> tok_dev(t) == x && exists|m: int|
            0 <= m < n && #[trigger] tok_of(logs, t, m)
}

/// Every occurrence an entry of `log` holds or a `Saw` of it lists is before `e` (the new entry's
/// own log is before it).
#[verifier::opaque]
pub open spec fn log_before(log: SubmitLog, e: EventRef) -> bool {
    forall|n: int, f: EventRef|
        #![trigger entry_has(log[n], f)]
        #![trigger entry_saw(log[n]).contains(f)]
        0 <= n < log.len() && (entry_has(log[n], f) || entry_saw(log[n]).contains(f)) ==> ref_lt(
            f,
            e,
        )
}

/// Every token of `ks` names an occurrence before `e` (the call's evidence is of earlier work).
#[verifier::opaque]
pub open spec fn named_before(ks: ISet<Know>, e: EventRef) -> bool {
    forall|t: Know| #[trigger] ks.contains(t) ==> ref_lt(tok_ref(t), e)
}

/// The run's logs are `before`'s with one more entry `new` on `dev`; everything else is `before`'s.
pub closed spec fn appends_one_entry(r0: Run, r1: Run, dev: DeviceId, new: Submission) -> bool {
    &&& r1.sid == r0.sid
    &&& r0.logs.contains_key(dev)
    &&& r1.logs == r0.logs.insert(dev, r0.logs[dev].push(new))
}

/// An entry of `before`'s logs is the same entry in `after`'s.
proof fn lemma_entry_kept(r0: Run, r1: Run, dev: DeviceId, new: Submission, x: DeviceId, n: int)
    requires
        appends_one_entry(r0, r1, dev, new),
        r0.logs.contains_key(x),
        0 <= n < r0.logs[x].len(),
    ensures
        r1.logs.contains_key(x),
        0 <= n < r1.logs[x].len(),
        r1.logs[x][n] == r0.logs[x][n],
{
    if x == dev {
        assert(r1.logs[x] == r0.logs[dev].push(new));
    }
}

/// An entry of `after`'s logs is `before`'s, or the new one.
proof fn lemma_entry_of_new(r0: Run, r1: Run, dev: DeviceId, new: Submission, x: DeviceId, n: int)
    requires
        appends_one_entry(r0, r1, dev, new),
        r1.logs.contains_key(x),
        0 <= n < r1.logs[x].len(),
    ensures
        (x == dev && n == r0.logs[dev].len()) ==> r1.logs[x][n] == new,
        !(x == dev && n == r0.logs[dev].len()) ==> r0.logs.contains_key(x) && 0 <= n
            < r0.logs[x].len() && r1.logs[x][n] == r0.logs[x][n],
{
    if x == dev {
        assert(r1.logs[x] == r0.logs[dev].push(new));
    }
}

/// A token of an entry of `before` is of the same entry in `after`.
proof fn lemma_tok_kept(r0: Run, r1: Run, dev: DeviceId, new: Submission, t: Know, m: int)
    requires
        appends_one_entry(r0, r1, dev, new),
        tok_of(r0.logs, t, m),
    ensures
        tok_of(r1.logs, t, m),
        r1.logs[tok_dev(t)][m] == r0.logs[tok_dev(t)][m],
{
    lemma_entry_kept(r0, r1, dev, new, tok_dev(t), m);
}

/// A token of an entry is logged there.
proof fn lemma_tok_logged(logs: IMap<DeviceId, SubmitLog>, t: Know, m: int)
    requires
        tok_of(logs, t, m),
    ensures
        logged(logs, tok_dev(t), m, tok_ref(t)),
{
}

/// One more entry: run `after` is `before` with entry `new` appended to `dev`'s log.
pub ghost struct LogAppend {
    /// The run before.
    pub before: Run,
    /// The run after.
    pub after: Run,
    /// The device whose log grew.
    pub dev: DeviceId,
    /// The new entry.
    pub new: Submission,
    /// Its first occurrence.
    pub first: EventRef,
}

/// `e` is the first occurrence entry `s` holds (an `Op`'s only one).
#[verifier::opaque]
pub open spec fn first_of(s: Submission, e: EventRef) -> bool {
    &&& entry_has(s, e)
    &&& forall|f: EventRef| #[trigger] entry_has(s, f) ==> f == e || ref_lt(e, f)
}

/// An `Op`'s only occurrence is its first.
pub proof fn lemma_first_op(s: Submission)
    requires
        s is Op,
    ensures
        first_of(s, s->Op_at),
{
    reveal(first_of);
    reveal(entry_has);
}

/// What any one more entry asks: the rules hold before, its number is above its log and its tokens,
/// and the logs name its tokens.
pub closed spec fn one_more_base(st: LogAppend) -> bool {
    &&& tokens_ok(st.before)
    &&& appends_one_entry(st.before, st.after, st.dev, st.new)
    &&& entries_hold(st.before.logs)
    &&& coral_runtime_submission::tokens::num_after(
        st.before.logs[st.dev],
        entry_known(st.new),
        entry_num(st.new),
    )
    &&& known_named(st.before.logs, st.before.sid, entry_known(st.new))
}

/// The preconditions of one more entry, named.
pub closed spec fn one_more_ok(st: LogAppend) -> bool {
    let (r0, r1, dev, new) = (st.before, st.after, st.dev, st.new);
    &&& one_more_base(st)
    &&& !(new is Saw)
    &&& first_of(new, st.first)
    &&& log_before(r0.logs[dev], st.first)
    &&& named_before(entry_known(new), st.first)
}

/// What a token held in `after` gives: its session, a number below its holder's, and an entry of
/// `before` with that number that holds its occurrence (the new entry's tokens are named in
/// `before`; an older entry's are by `before`'s rules).
proof fn lemma_held_tok(st: LogAppend, x: DeviceId, n: int, t: Know) -> (m: int)
    requires
        one_more_base(st),
        knew(st.after, x, n, t),
    ensures
        tok_sid(t) == st.before.sid,
        tok_num(t) < entry_num(st.after.logs[x][n]),
        tok_of(st.before.logs, t, m),
{
    let (r0, r1, dev, new) = (st.before, st.after, st.dev, st.new);
    reveal(tokens_ok);
    reveal(known_named);
    reveal(coral_runtime_submission::tokens::num_after);
    lemma_entry_of_new(r0, r1, dev, new, x, n);
    if x == dev && n == r0.logs[dev].len() {
        let ks = entry_known(new);
        assert(ks.contains(t));
        let m = choose|m: int| #[trigger]
            tok_of(r0.logs, t, m) && forall|e: EventRef|
                entry_has(r0.logs[tok_dev(t)][m], e) ==> #[trigger] ks.contains(tok_with(t, e));
        m
    } else {
        assert(knew(r0, x, n, t));
        match t {
            Know::Submitted(s, num, e, y) => {
                let m = choose|m: int| #[trigger]
                    logged(r0.logs, y, m, e) && entry_num(r0.logs[y][m]) == num;
                assert(tok_of(r0.logs, t, m));
                m
            },
            Know::Done(s, num, e, y) => {
                let m = choose|m: int| #[trigger]
                    logged(r0.logs, y, m, e) && entry_num(r0.logs[y][m]) == num;
                assert(tok_of(r0.logs, t, m));
                m
            },
        }
    }
}

/// Two entries of one log with one number are one entry.
proof fn lemma_num_one(r0: Run, y: DeviceId, m: int, m2: int)
    requires
        tokens_ok(r0),
        r0.logs.contains_key(y),
        0 <= m < r0.logs[y].len(),
        0 <= m2 < r0.logs[y].len(),
        entry_num(r0.logs[y][m]) == entry_num(r0.logs[y][m2]),
    ensures
        m == m2,
{
    reveal(tokens_ok);
    if m < m2 {
        assert(entry_num(r0.logs[y][m]) < entry_num(r0.logs[y][m2]));
    } else if m2 < m {
        assert(entry_num(r0.logs[y][m2]) < entry_num(r0.logs[y][m]));
    }
}

/// Tokens come by entry in `after`: a holder of one token of an entry holds the same kind for every
/// occurrence of it.
proof fn lemma_by_entry(st: LogAppend, x: DeviceId, n: int, t: Know, n0: int, e2: EventRef)
    requires
        one_more_base(st),
        knew(st.after, x, n, t),
        logged(st.after.logs, tok_dev(t), n0, e2),
        entry_num(st.after.logs[tok_dev(t)][n0]) == tok_num(t),
    ensures
        knew(st.after, x, n, tok_with(t, e2)),
{
    let (r0, r1, dev, new) = (st.before, st.after, st.dev, st.new);
    reveal(tokens_ok);
    reveal(known_named);
    reveal(coral_runtime_submission::tokens::num_after);
    let y = tok_dev(t);
    let m = lemma_held_tok(st, x, n, t);
    lemma_entry_of_new(r0, r1, dev, new, x, n);
    lemma_entry_of_new(r0, r1, dev, new, y, n0);
    if y == dev && n0 == r0.logs[dev].len() {
        assert(entry_num(r0.logs[dev][m]) < entry_num(new));
    } else {
        lemma_num_one(r0, y, m, n0);
        if x == dev && n == r0.logs[dev].len() {
            let ks = entry_known(new);
            assert(ks.contains(t));
            let m1 = choose|m1: int| #[trigger]
                tok_of(r0.logs, t, m1) && forall|e: EventRef|
                    entry_has(r0.logs[tok_dev(t)][m1], e) ==> #[trigger] ks.contains(
                        tok_with(t, e),
                    );
            lemma_num_one(r0, y, m1, n0);
            assert(entry_has(r0.logs[y][n0], e2));
            assert(ks.contains(tok_with(t, e2)));
        } else {
            assert(knew(r0, x, n, t));
            assert(logged(r0.logs, y, n0, e2));
            match t {
                Know::Submitted(s, num, e, z) => {
                    assert(knew(r0, x, n, Know::Submitted(s, num, e2, z)));
                },
                Know::Done(s, num, e, z) => {
                    assert(knew(r0, x, n, Know::Done(s, num, e2, z)));
                },
            }
        }
    }
}

/// A held `Done` names an occurrence before every occurrence its holder's log holds from the holder
/// on.
proof fn lemma_done_order(st: LogAppend, x: DeviceId, n: int, n2: int, t: Know, e2: EventRef)
    requires
        one_more_ok(st),
        t is Done,
        knew(st.after, x, n, t),
        n <= n2,
        logged(st.after.logs, x, n2, e2),
    ensures
        ref_lt(tok_ref(t), e2),
{
    let (r0, r1, dev, new) = (st.before, st.after, st.dev, st.new);
    reveal(tokens_ok);
    reveal(entries_hold);
    reveal(first_of);
    reveal(log_before);
    reveal(named_before);
    lemma_entry_of_new(r0, r1, dev, new, x, n);
    lemma_entry_of_new(r0, r1, dev, new, x, n2);
    if x == dev && n2 == r0.logs[dev].len() {
        assert(e2 == st.first || ref_lt(st.first, e2));
        if n == r0.logs[dev].len() {
            assert(entry_known(new).contains(t));
        } else {
            assert(knew(r0, x, n, t));
            if r0.logs[dev][n] is Saw {
                let m = choose|m: int| 0 <= m < n && #[trigger] tok_of(r0.logs, t, m);
                assert(entry_has(r0.logs[dev][m], tok_ref(t)));
            } else {
                let f = choose|f: EventRef| entry_has(r0.logs[dev][n], f);
                assert(logged(r0.logs, x, n, f));
                assert(ref_lt(f, st.first));
                match t {
                    Know::Done(s, num, e, z) => {
                        assert(knew(r0, x, n, Know::Done(s, num, e, z)));
                        assert(ref_lt(e, f));
                    },
                    _ => {},
                }
            }
        }
    } else {
        assert(!(x == dev && n == r0.logs[dev].len()));
        assert(knew(r0, x, n, t));
        assert(logged(r0.logs, x, n2, e2));
        match t {
            Know::Done(s, num, e, z) => {
                assert(knew(r0, x, n, Know::Done(s, num, e, z)));
            },
            _ => {},
        }
    }
}

/// **One entry more keeps the token rules**: a new `Op` or replay after every logged occurrence,
/// numbered above its log and above every token its call holds, holding tokens the logs name.
pub proof fn lemma_tokens_one_more(st: LogAppend)
    requires
        one_more_ok(st),
    ensures
        tokens_ok(st.after),
{
    let (r0, r1, dev, new) = (st.before, st.after, st.dev, st.new);
    reveal(coral_runtime_submission::tokens::num_after);
    assert forall|x: DeviceId, n: int, n2: int|
        r1.logs.contains_key(x) && 0 <= n < n2 < r1.logs[x].len() implies entry_num(
        #[trigger] r1.logs[x][n],
    ) < entry_num(#[trigger] r1.logs[x][n2]) by {
        reveal(tokens_ok);
        lemma_entry_of_new(r0, r1, dev, new, x, n);
        lemma_entry_of_new(r0, r1, dev, new, x, n2);
    }
    assert forall|x: DeviceId, n: int, t: Know| #[trigger] knew(r1, x, n, t) implies match t {
        Know::Submitted(s, num, e, y) => s == r1.sid && num < entry_num(r1.logs[x][n]) && exists|
            n0: int,
        | #[trigger]
            logged(r1.logs, y, n0, e) && entry_num(r1.logs[y][n0]) == num,
        Know::Done(s, num, e, y) => s == r1.sid && num < entry_num(r1.logs[x][n]) && exists|n0: int|
         #[trigger]
            logged(r1.logs, y, n0, e) && entry_num(r1.logs[y][n0]) == num,
    } by {
        let m = lemma_held_tok(st, x, n, t);
        lemma_tok_kept(r0, r1, dev, new, t, m);
        lemma_tok_logged(r1.logs, t, m);
    }
    assert forall|
        x: DeviceId,
        n: int,
        n2: int,
        s: SessionId,
        num: nat,
        e: EventRef,
        y: DeviceId,
        e2: EventRef,
    | #[trigger]
        knew(r1, x, n, Know::Done(s, num, e, y)) && n <= n2 && #[trigger] logged(
            r1.logs,
            x,
            n2,
            e2,
        ) implies ref_lt(e, e2) by {
        lemma_done_order(st, x, n, n2, Know::Done(s, num, e, y), e2);
    }
    assert forall|
        x: DeviceId,
        n: int,
        s: SessionId,
        num: nat,
        e: EventRef,
        y: DeviceId,
        n0: int,
        e2: EventRef,
    | #[trigger]
        knew(r1, x, n, Know::Submitted(s, num, e, y)) && #[trigger] logged(r1.logs, y, n0, e2)
            && entry_num(r1.logs[y][n0]) == num implies knew(
        r1,
        x,
        n,
        Know::Submitted(s, num, e2, y),
    ) by {
        lemma_by_entry(st, x, n, Know::Submitted(s, num, e, y), n0, e2);
    }
    assert forall|
        x: DeviceId,
        n: int,
        s: SessionId,
        num: nat,
        e: EventRef,
        y: DeviceId,
        n0: int,
        e2: EventRef,
    | #[trigger]
        knew(r1, x, n, Know::Done(s, num, e, y)) && #[trigger] logged(r1.logs, y, n0, e2)
            && entry_num(r1.logs[y][n0]) == num implies knew(
        r1,
        x,
        n,
        Know::Done(s, num, e2, y),
    ) by {
        lemma_by_entry(st, x, n, Know::Done(s, num, e, y), n0, e2);
    }
    reveal(tokens_ok);
}

/// A token named in earlier logs is named in later ones.
proof fn lemma_tok_of_grows(
    logs0: IMap<DeviceId, SubmitLog>,
    logs1: IMap<DeviceId, SubmitLog>,
    t: Know,
    m: int,
)
    requires
        tok_of(logs0, t, m),
        logs_extended(logs0, logs1),
    ensures
        tok_of(logs1, t, m),
        logs1[tok_dev(t)][m] == logs0[tok_dev(t)][m],
{
    reveal(logs_extended);
    assert(logs0[tok_dev(t)].is_prefix_of(logs1[tok_dev(t)]));
}

/// **Tokens the logs name stay named when the logs grow.**
pub proof fn lemma_known_named_grows(
    logs0: IMap<DeviceId, SubmitLog>,
    logs1: IMap<DeviceId, SubmitLog>,
    sid: SessionId,
    ks: ISet<Know>,
)
    requires
        known_named(logs0, sid, ks),
        logs_extended(logs0, logs1),
    ensures
        known_named(logs1, sid, ks),
{
    reveal(known_named);
    assert forall|t: Know| #[trigger] ks.contains(t) implies tok_sid(t) == sid && exists|m: int|
     #[trigger]
        tok_of(logs1, t, m) && forall|e: EventRef|
            entry_has(logs1[tok_dev(t)][m], e) ==> #[trigger] ks.contains(tok_with(t, e)) by {
        let m = choose|m: int| #[trigger]
            tok_of(logs0, t, m) && forall|e: EventRef|
                entry_has(logs0[tok_dev(t)][m], e) ==> #[trigger] ks.contains(tok_with(t, e));
        lemma_tok_of_grows(logs0, logs1, t, m);
    }
}

/// **An entry's tickets and its evidence are named by the logs that hold it.**
pub proof fn lemma_entry_named(
    logs: IMap<DeviceId, SubmitLog>,
    sid: SessionId,
    dev: DeviceId,
    m: int,
)
    requires
        logs.contains_key(dev),
        0 <= m < logs[dev].len(),
    ensures
        known_named(logs, sid, entry_tokens(sid, dev, logs[dev][m])),
        known_named(logs, sid, entry_dones(sid, dev, logs[dev][m])),
{
    reveal(known_named);
    reveal(entry_tokens);
    reveal(entry_dones);
    let entry = logs[dev][m];
    let (ts, ds) = (entry_tokens(sid, dev, entry), entry_dones(sid, dev, entry));
    assert forall|t: Know| #[trigger] ts.contains(t) implies tok_sid(t) == sid && exists|m2: int|
     #[trigger]
        tok_of(logs, t, m2) && forall|e: EventRef|
            entry_has(logs[tok_dev(t)][m2], e) ==> #[trigger] ts.contains(tok_with(t, e)) by {
        let e0 = choose|e: EventRef| #[trigger]
            entry_has(entry, e) && t == Know::Submitted(sid, entry_num(entry), e, dev);
        assert(tok_of(logs, t, m));
        assert forall|e: EventRef| entry_has(logs[tok_dev(t)][m], e) implies #[trigger] ts.contains(
            tok_with(t, e),
        ) by {
            assert(tok_with(t, e) == Know::Submitted(sid, entry_num(entry), e, dev));
        }
    }
    assert forall|t: Know| #[trigger] ds.contains(t) implies tok_sid(t) == sid && exists|m2: int|
     #[trigger]
        tok_of(logs, t, m2) && forall|e: EventRef|
            entry_has(logs[tok_dev(t)][m2], e) ==> #[trigger] ds.contains(tok_with(t, e)) by {
        let e0 = choose|e: EventRef| #[trigger]
            entry_has(entry, e) && t == Know::Done(sid, entry_num(entry), e, dev);
        assert(tok_of(logs, t, m));
        assert forall|e: EventRef| entry_has(logs[tok_dev(t)][m], e) implies #[trigger] ds.contains(
            tok_with(t, e),
        ) by {
            assert(tok_with(t, e) == Know::Done(sid, entry_num(entry), e, dev));
        }
    }
}

/// A token of a named set inside a larger set has its entry, and the larger set holds the same kind
/// for every occurrence.
proof fn lemma_named_in(
    logs: IMap<DeviceId, SubmitLog>,
    sid: SessionId,
    set: ISet<Know>,
    ks: ISet<Know>,
    t: Know,
)
    requires
        known_named(logs, sid, set),
        set.contains(t),
        forall|k: Know| #[trigger] set.contains(k) ==> ks.contains(k),
    ensures
        tok_sid(t) == sid && exists|m: int| #[trigger]
            tok_of(logs, t, m) && forall|e: EventRef|
                entry_has(logs[tok_dev(t)][m], e) ==> #[trigger] ks.contains(tok_with(t, e)),
{
    reveal(known_named);
    let m = choose|m: int| #[trigger]
        tok_of(logs, t, m) && forall|e: EventRef|
            entry_has(logs[tok_dev(t)][m], e) ==> #[trigger] set.contains(tok_with(t, e));
    assert forall|e: EventRef| entry_has(logs[tok_dev(t)][m], e) implies #[trigger] ks.contains(
        tok_with(t, e),
    ) by {
        assert(set.contains(tok_with(t, e)));
    }
}

/// **The tokens of named tickets and named evidence, together, are named**: what a call holds
/// (`known_of`).
pub proof fn lemma_known_of_named(
    logs: IMap<DeviceId, SubmitLog>,
    sid: SessionId,
    ts: Seq<ISet<Know>>,
    ds: Seq<ISet<Know>>,
)
    requires
        forall|i: int| 0 <= i < ts.len() ==> known_named(logs, sid, #[trigger] ts[i]),
        forall|i: int| 0 <= i < ds.len() ==> known_named(logs, sid, #[trigger] ds[i]),
    ensures
        known_named(logs, sid, coral_runtime_plugin::plugin::backend::known_of(ts, ds)),
{
    reveal(coral_runtime_plugin::plugin::backend::known_of);
    let ks = coral_runtime_plugin::plugin::backend::known_of(ts, ds);
    assert forall|t: Know| #[trigger] ks.contains(t) implies tok_sid(t) == sid && exists|m: int|
     #[trigger]
        tok_of(logs, t, m) && forall|e: EventRef|
            entry_has(logs[tok_dev(t)][m], e) ==> #[trigger] ks.contains(tok_with(t, e)) by {
        if exists|i: int| 0 <= i < ts.len() && #[trigger] ts[i].contains(t) {
            let i = choose|i: int| 0 <= i < ts.len() && #[trigger] ts[i].contains(t);
            assert forall|k: Know| #[trigger] ts[i].contains(k) implies ks.contains(k) by {}
            lemma_named_in(logs, sid, ts[i], ks, t);
        } else {
            let i = choose|i: int| 0 <= i < ds.len() && #[trigger] ds[i].contains(t);
            assert forall|k: Know| #[trigger] ds[i].contains(k) implies ks.contains(k) by {}
            lemma_named_in(logs, sid, ds[i], ks, t);
        }
    }
    reveal(known_named);
}

// ---------------------------------------------------------------- Waits, one entry at a time
/// Every wait of every entry names an occurrence before every occurrence the entry holds.
#[verifier::opaque]
pub open spec fn waits_name_earlier(r: Run) -> bool {
    forall|x: DeviceId, n: int, w: Wait, e: EventRef| #[trigger]
        entry_waits(r.logs[x][n]).contains(w) && #[trigger] logged(r.logs, x, n, e) ==> ref_lt(
            wait_ref(w),
            e,
        )
}

/// Every wait of every entry is backed by a token its call held: a device wait by a `Submitted`, a
/// host-observed wait by a `Done` of that part.
#[verifier::opaque]
pub open spec fn waits_backed(r: Run) -> bool {
    &&& forall|x: DeviceId, n: int, e: EventRef, y: DeviceId|
        r.logs.contains_key(x) && 0 <= n < r.logs[x].len() && #[trigger] entry_waits(
            r.logs[x][n],
        ).contains(Wait::Device(e, y)) ==> exists|num: nat| #[trigger]
            knew(r, x, n, Know::Submitted(r.sid, num, e, y))
    &&& forall|x: DeviceId, n: int, e: EventRef, y: DeviceId|
        r.logs.contains_key(x) && 0 <= n < r.logs[x].len() && #[trigger] entry_waits(
            r.logs[x][n],
        ).contains(Wait::HostObserved(e, y)) ==> exists|num: nat| #[trigger]
            knew(r, x, n, Know::Done(r.sid, num, e, y))
}

/// Every wait of entry `new` is backed by a token it holds: a device wait by a `Submitted`, a
/// host-observed wait by a `Done` of that part, in session `sid`.
#[verifier::opaque]
pub open spec fn waits_held(new: Submission, sid: SessionId) -> bool {
    &&& forall|e: EventRef, y: DeviceId| #[trigger]
        entry_waits(new).contains(Wait::Device(e, y)) ==> exists|num: nat| #[trigger]
            entry_known(new).contains(Know::Submitted(sid, num, e, y))
    &&& forall|e: EventRef, y: DeviceId| #[trigger]
        entry_waits(new).contains(Wait::HostObserved(e, y)) ==> exists|num: nat| #[trigger]
            entry_known(new).contains(Know::Done(sid, num, e, y))
}

/// An entry built from ticket and evidence token sets (a device call) holds its waits.
pub proof fn lemma_waits_held_of(
    new: Submission,
    sid: SessionId,
    ts: Seq<ISet<Know>>,
    ds: Seq<ISet<Know>>,
)
    requires
        entry_known(new) == coral_runtime_plugin::plugin::backend::known_of(ts, ds),
        entry_waits(new) == coral_runtime_plugin::plugin::backend::waits_of(sid, ts, ds),
    ensures
        waits_held(new, sid),
{
    reveal(waits_held);
    reveal(coral_runtime_plugin::plugin::backend::known_of);
    reveal(coral_runtime_plugin::plugin::backend::waits_of);
    assert forall|e: EventRef, y: DeviceId| #[trigger]
        entry_waits(new).contains(Wait::Device(e, y)) implies exists|num: nat| #[trigger]
        entry_known(new).contains(Know::Submitted(sid, num, e, y)) by {
        let (i, num) = choose|i: int, num: nat|
            0 <= i < ts.len() && #[trigger] ts[i].contains(Know::Submitted(sid, num, e, y));
        assert(entry_known(new).contains(Know::Submitted(sid, num, e, y)));
    }
    assert forall|e: EventRef, y: DeviceId| #[trigger]
        entry_waits(new).contains(Wait::HostObserved(e, y)) implies exists|num: nat| #[trigger]
        entry_known(new).contains(Know::Done(sid, num, e, y)) by {
        let (i, num) = choose|i: int, num: nat|
            0 <= i < ds.len() && #[trigger] ds[i].contains(Know::Done(sid, num, e, y));
        assert(entry_known(new).contains(Know::Done(sid, num, e, y)));
    }
}

/// **One entry more keeps every wait of an event before its entry, and backed**.
pub proof fn lemma_waits_one_more(st: LogAppend)
    requires
        one_more_ok(st),
        waits_held(st.new, st.before.sid),
        waits_name_earlier(st.before),
        waits_backed(st.before),
    ensures
        waits_name_earlier(st.after),
        waits_backed(st.after),
{
    let (r0, r1, dev, new) = (st.before, st.after, st.dev, st.new);
    reveal(waits_name_earlier);
    reveal(waits_backed);
    reveal(waits_held);
    reveal(named_before);
    reveal(first_of);
    let ks = entry_known(new);
    assert forall|x: DeviceId, n: int, w: Wait, e1: EventRef| #[trigger]
        entry_waits(r1.logs[x][n]).contains(w) && #[trigger] logged(
            r1.logs,
            x,
            n,
            e1,
        ) implies ref_lt(wait_ref(w), e1) by {
        lemma_entry_of_new(r0, r1, dev, new, x, n);
        if x == dev && n == r0.logs[dev].len() {
            assert(e1 == st.first || ref_lt(st.first, e1));
            let t = match w {
                Wait::Device(e, y) => {
                    let num = choose|num: nat| #[trigger]
                        ks.contains(Know::Submitted(r0.sid, num, e, y));
                    Know::Submitted(r0.sid, num, e, y)
                },
                Wait::HostObserved(e, y) => {
                    let num = choose|num: nat| #[trigger]
                        ks.contains(Know::Done(r0.sid, num, e, y));
                    Know::Done(r0.sid, num, e, y)
                },
            };
            assert(ks.contains(t));
        } else {
            assert(logged(r0.logs, x, n, e1));
            assert(entry_waits(r0.logs[x][n]).contains(w));
        }
    }
    assert forall|x: DeviceId, n: int, e: EventRef, y: DeviceId|
        r1.logs.contains_key(x) && 0 <= n < r1.logs[x].len() && #[trigger] entry_waits(
            r1.logs[x][n],
        ).contains(Wait::Device(e, y)) implies exists|num: nat| #[trigger]
        knew(r1, x, n, Know::Submitted(r1.sid, num, e, y)) by {
        lemma_entry_of_new(r0, r1, dev, new, x, n);
        if x == dev && n == r0.logs[dev].len() {
            let num = choose|num: nat| #[trigger] ks.contains(Know::Submitted(r0.sid, num, e, y));
            assert(knew(r1, x, n, Know::Submitted(r1.sid, num, e, y)));
        } else {
            let num = choose|num: nat| #[trigger]
                knew(r0, x, n, Know::Submitted(r0.sid, num, e, y));
            assert(knew(r1, x, n, Know::Submitted(r1.sid, num, e, y)));
        }
    }
    assert forall|x: DeviceId, n: int, e: EventRef, y: DeviceId|
        r1.logs.contains_key(x) && 0 <= n < r1.logs[x].len() && #[trigger] entry_waits(
            r1.logs[x][n],
        ).contains(Wait::HostObserved(e, y)) implies exists|num: nat| #[trigger]
        knew(r1, x, n, Know::Done(r1.sid, num, e, y)) by {
        lemma_entry_of_new(r0, r1, dev, new, x, n);
        if x == dev && n == r0.logs[dev].len() {
            let num = choose|num: nat| #[trigger] ks.contains(Know::Done(r0.sid, num, e, y));
            assert(knew(r1, x, n, Know::Done(r1.sid, num, e, y)));
        } else {
            let num = choose|num: nat| #[trigger] knew(r0, x, n, Know::Done(r0.sid, num, e, y));
            assert(knew(r1, x, n, Know::Done(r1.sid, num, e, y)));
        }
    }
}

// ---------------------------------------------------------------- The rules of a run, read off its
// logs and session
/// A run with these logs and this session; the rules above read nothing else of it.
pub closed spec fn log_run(logs: IMap<DeviceId, SubmitLog>, sid: SessionId) -> Run {
    Run { logs, sid, ..arbitrary() }
}

/// **What the logs and the session keep, the run keeps**: the token rules and the waits' two facts
/// read only the run's logs and session.
pub proof fn lemma_log_run(r: Run)
    requires
        tokens_ok(log_run(r.logs, r.sid)),
        waits_name_earlier(log_run(r.logs, r.sid)),
        waits_backed(log_run(r.logs, r.sid)),
    ensures
        tokens_ok(r),
        waits_name_earlier(r),
        waits_backed(r),
{
    let r0 = log_run(r.logs, r.sid);
    reveal(tokens_ok);
    reveal(waits_name_earlier);
    reveal(waits_backed);
    assert forall|x: DeviceId, n: int, t: Know| #[trigger]
        knew(r, x, n, t) <==> knew(r0, x, n, t) by {}
    assert forall|x: DeviceId, n: int, e: EventRef, y: DeviceId|
        r.logs.contains_key(x) && 0 <= n < r.logs[x].len() && #[trigger] entry_waits(
            r.logs[x][n],
        ).contains(Wait::Device(e, y)) implies exists|num: nat| #[trigger]
        knew(r, x, n, Know::Submitted(r.sid, num, e, y)) by {
        let num = choose|num: nat| #[trigger] knew(r0, x, n, Know::Submitted(r0.sid, num, e, y));
        assert(knew(r, x, n, Know::Submitted(r.sid, num, e, y)));
    }
    assert forall|x: DeviceId, n: int, e: EventRef, y: DeviceId|
        r.logs.contains_key(x) && 0 <= n < r.logs[x].len() && #[trigger] entry_waits(
            r.logs[x][n],
        ).contains(Wait::HostObserved(e, y)) implies exists|num: nat| #[trigger]
        knew(r, x, n, Know::Done(r.sid, num, e, y)) by {
        let num = choose|num: nat| #[trigger] knew(r0, x, n, Know::Done(r0.sid, num, e, y));
        assert(knew(r, x, n, Know::Done(r.sid, num, e, y)));
    }
}

// ---------------------------------------------------------------- What a session's state keeps,
// one call at a time
/// What the session's logs keep (Sides' invariant names it over its logs and session).
#[verifier::opaque]
pub open spec fn tokens_inv(logs: IMap<DeviceId, SubmitLog>, sid: SessionId) -> bool {
    &&& tokens_ok(log_run(logs, sid))
    &&& waits_name_earlier(log_run(logs, sid))
    &&& waits_backed(log_run(logs, sid))
    &&& entries_hold(logs)
}

/// Logs that are all empty keep it.
pub proof fn lemma_tokens_inv_fresh(logs: IMap<DeviceId, SubmitLog>, sid: SessionId)
    requires
        forall|x: DeviceId| #[trigger] logs.contains_key(x) ==> logs[x].len() == 0,
    ensures
        tokens_inv(logs, sid),
{
    reveal(tokens_inv);
    reveal(tokens_ok);
    reveal(waits_name_earlier);
    reveal(waits_backed);
    reveal(entries_hold);
    let r = log_run(logs, sid);
    assert forall|x: DeviceId, n: int, t: Know| !#[trigger] knew(r, x, n, t) by {}
    assert forall|x: DeviceId, n: int, e: EventRef| !#[trigger] logged(r.logs, x, n, e) by {}
}

/// One entry more (an `Op` or a replay), its first occurrence after its log and after all it holds,
/// keeps it.
pub proof fn lemma_tokens_inv_more(
    logs0: IMap<DeviceId, SubmitLog>,
    sid: SessionId,
    dev: DeviceId,
    new: Submission,
    first: EventRef,
)
    requires
        tokens_inv(logs0, sid),
        logs0.contains_key(dev),
        !(new is Saw),
        first_of(new, first),
        log_before(logs0[dev], first),
        named_before(entry_known(new), first),
        coral_runtime_submission::tokens::num_after(logs0[dev], entry_known(new), entry_num(new)),
        known_named(logs0, sid, entry_known(new)),
        waits_held(new, sid),
    ensures
        tokens_inv(logs0.insert(dev, logs0[dev].push(new)), sid),
{
    reveal(tokens_inv);
    let logs1 = logs0.insert(dev, logs0[dev].push(new));
    let st = LogAppend { before: log_run(logs0, sid), after: log_run(logs1, sid), dev, new, first };
    assert(one_more_ok(st));
    lemma_tokens_one_more(st);
    lemma_waits_one_more(st);
    reveal(entries_hold);
    reveal(first_of);
    assert forall|x: DeviceId, n: int|
        logs1.contains_key(x) && 0 <= n < logs1[x].len() && !((
        #[trigger] logs1[x][n]) is Saw) implies exists|f: EventRef| entry_has(logs1[x][n], f) by {
        lemma_entry_of_new(st.before, st.after, dev, new, x, n);
        if x == dev && n == logs0[dev].len() {
            assert(entry_has(new, first));
        }
    }
    assert forall|x: DeviceId, n: int, t: Know|
        logs1.contains_key(x) && 0 <= n < logs1[x].len() && (#[trigger] logs1[x][n]) is Saw
            && #[trigger] entry_known(logs1[x][n]).contains(t) implies tok_dev(t) == x && exists|
        m: int,
    |
        0 <= m < n && #[trigger] tok_of(logs1, t, m) by {
        lemma_entry_of_new(st.before, st.after, dev, new, x, n);
        let m = choose|m: int| 0 <= m < n && #[trigger] tok_of(logs0, t, m);
        lemma_tok_kept(st.before, st.after, dev, new, t, m);
    }
}

/// **One more entry keeps what the session's logs keep**: a new `Op` on `dev`'s log after its
/// entries, numbered above them and its held tokens, holding tokens the logs name and before it,
/// each wait backed by one of them.
pub proof fn lemma_tokens_inv_one_more(
    logs0: IMap<DeviceId, SubmitLog>,
    sid: SessionId,
    dev: DeviceId,
    new: Submission,
)
    requires
        tokens_inv(logs0, sid),
        logs0.contains_key(dev),
        new is Op,
        log_before(logs0[dev], new->Op_at),
        named_before(entry_known(new), new->Op_at),
        coral_runtime_submission::tokens::num_after(logs0[dev], entry_known(new), entry_num(new)),
        known_named(logs0, sid, entry_known(new)),
        waits_held(new, sid),
    ensures
        tokens_inv(logs0.insert(dev, logs0[dev].push(new)), sid),
{
    lemma_first_op(new);
    lemma_tokens_inv_more(logs0, sid, dev, new, new->Op_at);
}

/// **One more `Saw` keeps what the session's logs keep**: a `Saw` on `dev`'s log listing nothing,
/// numbered above its log and its tokens, holding `Done`s of earlier entries of that same log that
/// the logs name. It holds no occurrence and waits on nothing.
pub proof fn lemma_tokens_inv_saw(
    logs0: IMap<DeviceId, SubmitLog>,
    sid: SessionId,
    dev: DeviceId,
    new: Submission,
)
    requires
        tokens_inv(logs0, sid),
        logs0.contains_key(dev),
        new is Saw,
        entry_saw(new) == ISet::<EventRef>::empty(),
        coral_runtime_submission::tokens::num_after(logs0[dev], entry_known(new), entry_num(new)),
        known_named(logs0, sid, entry_known(new)),
        forall|t: Know| #[trigger] entry_known(new).contains(t) ==> t is Done && t->Done_3 == dev,
    ensures
        tokens_inv(logs0.insert(dev, logs0[dev].push(new)), sid),
{
    reveal(tokens_inv);
    let logs1 = logs0.insert(dev, logs0[dev].push(new));
    let (r0, r1) = (log_run(logs0, sid), log_run(logs1, sid));
    let st = LogAppend { before: r0, after: r1, dev, new, first: arbitrary() };
    assert(one_more_base(st));
    reveal(entry_has);
    // The new entry holds no occurrence.
    assert forall|x: DeviceId, n: int, e: EventRef| #[trigger] logged(r1.logs, x, n, e) implies !(x
        == dev && n == logs0[dev].len()) && logged(r0.logs, x, n, e) by {
        lemma_entry_of_new(r0, r1, dev, new, x, n);
    }
    assert(tokens_ok(r1)) by {
        reveal(coral_runtime_submission::tokens::num_after);
        assert forall|x: DeviceId, n: int, n2: int|
            r1.logs.contains_key(x) && 0 <= n < n2 < r1.logs[x].len() implies entry_num(
            #[trigger] r1.logs[x][n],
        ) < entry_num(#[trigger] r1.logs[x][n2]) by {
            reveal(tokens_ok);
            lemma_entry_of_new(r0, r1, dev, new, x, n);
            lemma_entry_of_new(r0, r1, dev, new, x, n2);
        }
        assert forall|x: DeviceId, n: int, t: Know| #[trigger] knew(r1, x, n, t) implies match t {
            Know::Submitted(s, num, e, y) => s == r1.sid && num < entry_num(r1.logs[x][n])
                && exists|n0: int| #[trigger]
                logged(r1.logs, y, n0, e) && entry_num(r1.logs[y][n0]) == num,
            Know::Done(s, num, e, y) => s == r1.sid && num < entry_num(r1.logs[x][n]) && exists|
                n0: int,
            | #[trigger]
                logged(r1.logs, y, n0, e) && entry_num(r1.logs[y][n0]) == num,
        } by {
            let m = lemma_held_tok(st, x, n, t);
            lemma_tok_kept(r0, r1, dev, new, t, m);
            lemma_tok_logged(r1.logs, t, m);
        }
        assert forall|
            x: DeviceId,
            n: int,
            n2: int,
            s: SessionId,
            num: nat,
            e: EventRef,
            y: DeviceId,
            e2: EventRef,
        | #[trigger]
            knew(r1, x, n, Know::Done(s, num, e, y)) && n <= n2 && #[trigger] logged(
                r1.logs,
                x,
                n2,
                e2,
            ) implies ref_lt(e, e2) by {
            reveal(tokens_ok);
            lemma_entry_of_new(r0, r1, dev, new, x, n);
            assert(knew(r0, x, n, Know::Done(s, num, e, y)));
        }
        assert forall|
            x: DeviceId,
            n: int,
            s: SessionId,
            num: nat,
            e: EventRef,
            y: DeviceId,
            n0: int,
            e2: EventRef,
        | #[trigger]
            knew(r1, x, n, Know::Submitted(s, num, e, y)) && #[trigger] logged(r1.logs, y, n0, e2)
                && entry_num(r1.logs[y][n0]) == num implies knew(
            r1,
            x,
            n,
            Know::Submitted(s, num, e2, y),
        ) by {
            lemma_by_entry(st, x, n, Know::Submitted(s, num, e, y), n0, e2);
        }
        assert forall|
            x: DeviceId,
            n: int,
            s: SessionId,
            num: nat,
            e: EventRef,
            y: DeviceId,
            n0: int,
            e2: EventRef,
        | #[trigger]
            knew(r1, x, n, Know::Done(s, num, e, y)) && #[trigger] logged(r1.logs, y, n0, e2)
                && entry_num(r1.logs[y][n0]) == num implies knew(
            r1,
            x,
            n,
            Know::Done(s, num, e2, y),
        ) by {
            lemma_by_entry(st, x, n, Know::Done(s, num, e, y), n0, e2);
        }
        reveal(tokens_ok);
    }
    assert(waits_name_earlier(r1)) by {
        reveal(waits_name_earlier);
        assert forall|x: DeviceId, n: int, w: Wait, e: EventRef| #[trigger]
            entry_waits(r1.logs[x][n]).contains(w) && #[trigger] logged(
                r1.logs,
                x,
                n,
                e,
            ) implies ref_lt(wait_ref(w), e) by {
            lemma_entry_of_new(r0, r1, dev, new, x, n);
        }
    }
    assert(waits_backed(r1)) by {
        reveal(waits_backed);
        assert forall|x: DeviceId, n: int, e: EventRef, y: DeviceId|
            r1.logs.contains_key(x) && 0 <= n < r1.logs[x].len() && #[trigger] entry_waits(
                r1.logs[x][n],
            ).contains(Wait::Device(e, y)) implies exists|num: nat| #[trigger]
            knew(r1, x, n, Know::Submitted(r1.sid, num, e, y)) by {
            lemma_entry_of_new(r0, r1, dev, new, x, n);
            let num = choose|num: nat| #[trigger]
                knew(r0, x, n, Know::Submitted(r0.sid, num, e, y));
            assert(knew(r1, x, n, Know::Submitted(r1.sid, num, e, y)));
        }
        assert forall|x: DeviceId, n: int, e: EventRef, y: DeviceId|
            r1.logs.contains_key(x) && 0 <= n < r1.logs[x].len() && #[trigger] entry_waits(
                r1.logs[x][n],
            ).contains(Wait::HostObserved(e, y)) implies exists|num: nat| #[trigger]
            knew(r1, x, n, Know::Done(r1.sid, num, e, y)) by {
            lemma_entry_of_new(r0, r1, dev, new, x, n);
            let num = choose|num: nat| #[trigger] knew(r0, x, n, Know::Done(r0.sid, num, e, y));
            assert(knew(r1, x, n, Know::Done(r1.sid, num, e, y)));
        }
    }
    reveal(entries_hold);
    assert forall|x: DeviceId, n: int|
        logs1.contains_key(x) && 0 <= n < logs1[x].len() && !((
        #[trigger] logs1[x][n]) is Saw) implies exists|f: EventRef| entry_has(logs1[x][n], f) by {
        lemma_entry_of_new(r0, r1, dev, new, x, n);
    }
    assert forall|x: DeviceId, n: int, t: Know|
        logs1.contains_key(x) && 0 <= n < logs1[x].len() && (#[trigger] logs1[x][n]) is Saw
            && #[trigger] entry_known(logs1[x][n]).contains(t) implies tok_dev(t) == x && exists|
        m: int,
    |
        0 <= m < n && #[trigger] tok_of(logs1, t, m) by {
        lemma_entry_of_new(r0, r1, dev, new, x, n);
        if x == dev && n == logs0[dev].len() {
            reveal(known_named);
            assert(entry_known(new).contains(t));
            let m = choose|m: int| #[trigger]
                tok_of(logs0, t, m) && forall|e: EventRef|
                    entry_has(logs0[tok_dev(t)][m], e) ==> #[trigger] entry_known(new).contains(
                        tok_with(t, e),
                    );
            lemma_tok_kept(r0, r1, dev, new, t, m);
        } else {
            let m = choose|m: int| 0 <= m < n && #[trigger] tok_of(logs0, t, m);
            lemma_tok_kept(r0, r1, dev, new, t, m);
        }
    }
}

// ---------------------------------------------------------------- Tickets stay on devices
/// Every ticket token of `ks` names a part on a device of `ids`.
#[verifier::opaque]
pub open spec fn tickets_in(ks: ISet<Know>, ids: ISet<DeviceId>) -> bool {
    forall|s: SessionId, num: nat, e: EventRef, y: DeviceId| #[trigger]
        ks.contains(Know::Submitted(s, num, e, y)) ==> ids.contains(y)
}

/// Every ticket an entry of `logs` held names a part on a device of `ids`, and was held by an entry
/// of a log of `ids` (a host takes completion evidence only).
#[verifier::opaque]
pub open spec fn tickets_kept(logs: IMap<DeviceId, SubmitLog>, ids: ISet<DeviceId>) -> bool {
    forall|x: DeviceId, n: int, s: SessionId, num: nat, e: EventRef, y: DeviceId|
        logs.contains_key(x) && 0 <= n < logs[x].len() && #[trigger] entry_known(
            logs[x][n],
        ).contains(Know::Submitted(s, num, e, y)) ==> ids.contains(x) && ids.contains(y)
}

/// Logs that are all empty keep their tickets.
pub proof fn lemma_tickets_kept_fresh(logs: IMap<DeviceId, SubmitLog>, ids: ISet<DeviceId>)
    requires
        forall|x: DeviceId| #[trigger] logs.contains_key(x) ==> logs[x].len() == 0,
    ensures
        tickets_kept(logs, ids),
{
    reveal(tickets_kept);
}

/// One more entry on `dev`'s log keeps the tickets: its tickets are of devices of `ids`, and if
/// `dev` is not one of them it holds none.
pub proof fn lemma_tickets_kept_one_more(
    logs0: IMap<DeviceId, SubmitLog>,
    ids: ISet<DeviceId>,
    dev: DeviceId,
    new: Submission,
)
    requires
        tickets_kept(logs0, ids),
        logs0.contains_key(dev),
        tickets_in(entry_known(new), ids),
        !ids.contains(dev) ==> tickets_in(entry_known(new), ISet::empty()),
    ensures
        tickets_kept(logs0.insert(dev, logs0[dev].push(new)), ids),
{
    reveal(tickets_kept);
    reveal(tickets_in);
    let logs1 = logs0.insert(dev, logs0[dev].push(new));
    assert forall|x: DeviceId, n: int, s: SessionId, num: nat, e: EventRef, y: DeviceId|
        logs1.contains_key(x) && 0 <= n < logs1[x].len() && #[trigger] entry_known(
            logs1[x][n],
        ).contains(Know::Submitted(s, num, e, y)) implies ids.contains(x) && ids.contains(y) by {
        if x == dev && n == logs0[dev].len() {
            assert(logs1[x][n] == new);
            assert(entry_known(new).contains(Know::Submitted(s, num, e, y)));
        } else {
            assert(logs1[x][n] == logs0[x][n]);
            assert(entry_known(logs0[x][n]).contains(Know::Submitted(s, num, e, y)));
        }
    }
}

/// Tokens with no ticket have their tickets anywhere.
pub proof fn lemma_tickets_in_none(ks: ISet<Know>, ids: ISet<DeviceId>)
    requires
        tickets_in(ks, ISet::empty()),
    ensures
        tickets_in(ks, ids),
{
    reveal(tickets_in);
}

/// A host call's evidence holds no ticket.
pub proof fn lemma_held_no_ticket(ds: Seq<&coral_runtime_submission::tokens::Done>)
    ensures
        tickets_in(coral_runtime_submission::tokens::held_known(Seq::empty(), ds), ISet::empty()),
{
    reveal(tickets_in);
    reveal(coral_runtime_submission::tokens::held_known);
    assert forall|s: SessionId, num: nat, e: EventRef, y: DeviceId| #[trigger]
        coral_runtime_submission::tokens::held_known(Seq::empty(), ds).contains(
            Know::Submitted(s, num, e, y),
        ) implies ISet::<DeviceId>::empty().contains(y) by {
        let i = choose|i: int|
            0 <= i < ds.len() && #[trigger] ds[i].tokens().contains(Know::Submitted(s, num, e, y));
        reveal(coral_runtime_submission::tokens::Done::tokens);
        assert(ds[i].tokens().contains(Know::Submitted(s, num, e, y)));
    }
}

/// Every ticket any call held is of a part on a device, never the host's.
#[verifier::opaque]
pub open spec fn submitted_on_devices(d: Deployment, r: Run) -> bool {
    forall|dev: DeviceId, n: int, s: SessionId, num: nat, e: EventRef, x: DeviceId| #[trigger]
        knew(r, dev, n, Know::Submitted(s, num, e, x)) ==> !is_host(d.devices, x)
}

/// No call that made an entry of a host's log held a ticket: a host call takes completion evidence
/// only.
#[verifier::opaque]
pub open spec fn host_holds_no_ticket(d: Deployment, r: Run) -> bool {
    forall|dev: DeviceId, n: int, s: SessionId, num: nat, e: EventRef, x: DeviceId| #[trigger]
        knew(r, dev, n, Know::Submitted(s, num, e, x)) ==> !is_host(d.devices, dev)
}

/// **Tickets on devices**: logs that keep their tickets on devices none of which is a host give
/// both facts.
pub proof fn lemma_tickets_named(d: Deployment, r: Run, ids: ISet<DeviceId>)
    requires
        tickets_kept(r.logs, ids),
        forall|y: DeviceId| #[trigger] ids.contains(y) ==> !is_host(d.devices, y),
    ensures
        submitted_on_devices(d, r),
        host_holds_no_ticket(d, r),
{
    reveal(tickets_kept);
    reveal(submitted_on_devices);
    reveal(host_holds_no_ticket);
}

} // verus!
