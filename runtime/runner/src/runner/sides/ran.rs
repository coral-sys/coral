//! `Sides::ran`, the map that trust assumption `run-host-truthful` takes: it names exactly the
//! entries of the hosts' logs, each with the work that its side kept.
use super::*;
#[cfg(verus_keep_ghost)]
use super::logs_map::{lemma_host_ran_found, lemma_host_ran_some};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::host::slot_filled;

verus! {

impl<B: Backend> Sides<B> {
    /// Entry `n` of host `j`'s log is in the map, with the work its side kept.
    pub proof fn lemma_ran_at(&self, j: int, n: int)
        requires
            self.inv(),
            0 <= j < self.hosts().len(),
            0 <= n < self.hosts()[j].log().len(),
        ensures
            self.ran().contains_key((self.hosts()[j].host(), n)),
            self.ran()[(self.hosts()[j].host(), n)] == self.hosts()[j].ran()[n],
    {
        let hs = self.hosts();
        lemma_host_ran_found(hs, hs[j].host(), hs.len() as int, j);
        hs[j].lemma_ran_len();
    }

    /// Host `j` keeps the work of each entry of its log.
    pub proof fn lemma_owner_ran_len(&self, j: int)
        requires
            self.inv(),
            0 <= j < self.hosts().len(),
        ensures
            self.hosts()[j].ran().len() == self.hosts()[j].log().len(),
    {
        self.hosts()[j].lemma_ran_len();
    }

    /// Each unit that ran on host `j` left as many bytes as its slot has.
    pub proof fn lemma_owner_filled(&self, j: int, n: int)
        requires
            self.inv(),
            0 <= j < self.hosts().len(),
            0 <= n < self.hosts()[j].ran().len(),
        ensures
            slot_filled(self.hosts()[j].ran()[n]),
    {
        self.hosts()[j].lemma_ran_filled(n);
    }

    /// Nothing ran on host `j` exactly where its log has a `Saw`.
    pub proof fn lemma_owner_ran_saw(&self, j: int, n: int)
        requires
            self.inv(),
            0 <= j < self.hosts().len(),
            0 <= n < self.hosts()[j].log().len(),
        ensures
            n < self.hosts()[j].ran().len(),
            self.hosts()[j].ran()[n] is Saw <==> self.hosts()[j].log()[n] is Saw,
    {
        self.hosts()[j].lemma_ran_saw(n);
    }

    /// The map names nothing but the hosts' entries.
    pub proof fn lemma_ran_only(&self, k: (DeviceId, int)) -> (j: int)
        requires
            self.inv(),
            self.ran().contains_key(k),
        ensures
            0 <= j < self.hosts().len(),
            self.hosts()[j].host() == k.0,
            0 <= k.1 < self.hosts()[j].log().len(),
            self.ran()[k] == self.hosts()[j].ran()[k.1],
    {
        let hs = self.hosts();
        let j = lemma_host_ran_some(hs, k.0, hs.len() as int);
        hs[j].lemma_ran_len();
        j
    }

    /// Over the run's logs: every entry of a host is in the map (`host_thread_logged`'s second
    /// clause names it).
    pub proof fn lemma_ran_logged(
        &self,
        logs: IMap<DeviceId, SubmitLog>,
        j: int,
        n: int,
        e: EventRef,
    )
        requires
            self.inv(),
            self.logs_are(logs),
            0 <= j < self.hosts().len(),
            logged(logs, self.hosts()[j].host(), n, e),
        ensures
            self.ran().contains_key((self.hosts()[j].host(), n)),
    {
        reveal(Sides::logs_are);
        assert(logs[self.hosts()[j].host()] == self.hosts()[j].log());
        self.lemma_ran_at(j, n);
    }
}

} // verus!
