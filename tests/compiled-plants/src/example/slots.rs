//! **A host that reads the first result out of its slot**, beside the run of `history`
//! (`a_read_gives_what_was_put`). By its note it got the bytes that the read-back brought: what is
//! believed of slots is true of it. The same log with a note of other bytes is refused, and so is
//! one whose read stands before the read-back.
#[cfg(verus_keep_ghost)]
use crate::bytes::*;
#[cfg(verus_keep_ghost)]
use crate::example::history::*;
#[cfg(verus_keep_ghost)]
use crate::example::story::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::calls::EntryNote;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::known::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::laid::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::noted::ops_before;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::story::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::HostWorkEntry;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// The host's one entry, a read, made as entry number `num`.
pub(crate) open spec fn read_entry(num: nat) -> Submission {
    Submission::Op {
        at: at(2),
        num,
        stream: 0,
        sent: Seq::empty(),
        staged: None,
        waits: ISet::empty(),
        known: ISet::empty(),
    }
}

/// The run with that entry in the host's log.
pub(crate) open spec fn with_read(num: nat) -> Run {
    Run { logs: run().logs.insert(host(), seq![read_entry(num)]), ..run() }
}

/// Its note: the first result's slot, and the bytes that came of it.
// verus-lint: allow(bytes): the bytes of an array, which the model lays over a range
pub(crate) open spec fn read_note(bytes: Seq<u8>) -> IMap<(DeviceId, int), HostWorkEntry> {
    IMap::empty().insert((host(), 0int), HostWorkEntry::Read { src: array_at(6).at, bytes })
}

/// What the entries put on the host: the third and the sixth of the device a result each, and
/// nothing else.
proof fn lemma_puts(num: nat, bytes: Seq<u8>)
    ensures
        put_on_host(with_read(num), device_told(), read_note(bytes), host(), 0) is None,
        forall|n: int|
            0 <= n < 6 ==> (#[trigger] put_on_host(
                with_read(num),
                device_told(),
                read_note(bytes),
                chip(),
                n,
            )) == (if n == 2 {
                Some(array_at(6))
            } else if n == 5 {
                Some(array_at(10))
            } else {
                None
            }),
{
    let r = with_read(num);
    assert(r.logs[chip()] == run().logs[chip()]);
    reveal(put_on_host);
    assert forall|n: int| 0 <= n < 6 implies (#[trigger] put_on_host(
        r,
        device_told(),
        read_note(bytes),
        chip(),
        n,
    )) == (if n == 2 {
        Some(array_at(6))
    } else if n == 5 {
        Some(array_at(10))
    } else {
        None
    }) by {
        lemma_turns(n);
        assert(r.logs[chip()][n] == entry_at(n));
        assert(story_of_two().entries[n].note == note_at(n));
        assert(n == 0 || n == 1 || n == 2 || n == 3 || n == 4 || n == 5);
    }
}

/// A read that is noted with array `a` of the slot, and that the logs bear out, stands behind the
/// read-back and has its bytes.
proof fn lemma_only_put(num: nat, bytes: Seq<u8>)
    requires
        reads_give_what_was_put(with_read(num), device_told(), read_note(bytes)),
    ensures
        2 < num && bytes == array_at(6).bytes,
{
    let (r, t, ran) = (with_read(num), device_told(), read_note(bytes));
    let a = Laid { at: array_at(6).at, bytes };
    assert(logged(r.logs, host(), 0, at(2))) by {
        reveal(entry_has);
    }
    assert(ran[(host(), 0int)] == (HostWorkEntry::Read { src: a.at, bytes }));
    reveal(reads_give_what_was_put);
    let read = InLog { log: host(), n: 0 };
    let put = choose|put: InLog| #[trigger] last_put(r, t, ran, read, a, put);
    let (y, m) = (put.log, put.n);
    lemma_puts(num, bytes);
    reveal(last_put);
    assert(y == chip() || y == host());
    assert(y == chip());
    assert(put_on_host(r, t, ran, chip(), m) == Some(a));
    assert(m == 2);
    assert(r.logs[chip()][2] == entry_at(2));
}

/// **What is believed of slots can be true, and is not true of everything**: a read that gave the
/// bytes which the driver had brought meets it; one that gave others does not, nor one that was
/// made before the bytes had come.
pub(crate) proof fn a_read_gives_what_was_put()
    ensures
        reads_give_what_was_put(with_read(6), device_told(), read_note(array_at(6).bytes)),
        !reads_give_what_was_put(with_read(6), device_told(), read_note(same_bytes(4, 40))),
        !reads_give_what_was_put(with_read(2), device_told(), read_note(array_at(6).bytes)),
{
    let (r, t, ran, a) = (with_read(6), device_told(), read_note(array_at(6).bytes), array_at(6));
    lemma_puts(6, a.bytes);
    lemma_turns(2);
    lemma_ends_told();
    assert(may_tell(t.calls, t.story, 2)) by {
        reveal(may_tell);
    }
    assert(r.logs[chip()] == run().logs[chip()] && r.logs[chip()][2] == entry_at(2));
    let (read, put) = (InLog { log: host(), n: 0 }, InLog { log: chip(), n: 2 });
    assert(last_put(r, t, ran, read, a, put)) by {
        reveal(last_put);
        assert forall|z: DeviceId, k: int|
            r.logs.contains_key(z) && 0 <= k < r.logs[z].len() && !(z == chip() && k
                == 2) implies match #[trigger] put_on_host(r, t, ran, z, k) {
            Some(b) => b.at.addrs().disjoint(a.at.addrs()),
            None => true,
        } by {
            assert(z == chip() || z == host());
        }
    }
    assert(reads_give_what_was_put(r, t, ran)) by {
        reveal(reads_give_what_was_put);
        assert(Laid { at: a.at, bytes: a.bytes } == a);
        assert forall|x: DeviceId, n: int, e: EventRef| #[trigger]
            logged(r.logs, x, n, e) && ran.contains_key((x, n)) implies match ran[(x, n)] {
            HostWorkEntry::Read { src, bytes } => exists|put: InLog| #[trigger]
                last_put(r, t, ran, InLog { log: x, n }, Laid { at: src, bytes }, put),
            _ => true,
        } by {
            assert(x == host() && n == 0);
            if let HostWorkEntry::Read { src, bytes } = ran[(x, n)] {
                assert(Laid { at: src, bytes } == a);
                assert(last_put(r, t, ran, InLog { log: x, n }, Laid { at: src, bytes }, put));
            }
        }
    }
    if reads_give_what_was_put(with_read(6), t, read_note(same_bytes(4, 40))) {
        lemma_only_put(6, same_bytes(4, 40));
        assert(same_bytes(4, 40)[0] == 40u8 && a.bytes[0] == 31u8);
    }
    if reads_give_what_was_put(with_read(2), t, ran) {
        lemma_only_put(2, a.bytes);
    }
}

} // verus!
