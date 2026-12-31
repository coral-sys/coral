//! **To which token sequence the pages of an offload belong**, by the session's cache.
#[cfg(verus_keep_ghost)]
use super::super::calls::run::all_of;
use super::super::tiered_marks::TieredMarks;
use super::super::transfer_requests::Piece;
use super::super::transfers::RequestTextPages;
use super::*;

verus! {

impl<C: PrefixMarks> SessionPrefixCache<TieredMarks<C>> {
    /// `Cache::windowed_pages_owned`.
    pub(in crate::session::control::prefix_cache) open(super) spec fn windowed_pages_owned(
        &self,
        p: Piece,
    ) -> bool {
        self.cache.windowed_pages_owned(p)
    }
}

impl<O: OpList, R: StepRule<O>> EngineHandle<O, R> {
    /// `EngineHandle::cache_run`.
    pub(in crate::session::control::prefix_cache) fn ask_run<C: PrefixMarks>(
        &self,
        a: &SessionPrefixCache<TieredMarks<C>>,
        p: &Piece,
    ) -> (r: Option<(usize, usize, Ghost<RequestTextPages>)>)
        requires
            self.inv() && a.inv(self.name()) && p.is_well_formed() && a.windowed_pages_owned(*p),
        ensures
            r matches Some((n, place, w)) ==> {
                &&& 0 < n <= p.marks@.len() && n <= place + 1 && w@.chain.len() == (place + 1)
                    * self.pages().sizes()[0] && w@.right(self.steps(), self.pages())
                &&& all_of(w@, self.pages(), *p, n as int, place as int)
            },
    {
        self.cache_run(&a.cache, p)
    }
}

} // verus!
