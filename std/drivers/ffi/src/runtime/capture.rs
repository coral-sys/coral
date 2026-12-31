//! **What a capture leaves on record**: its beginning and end, the calls that wait for it, and the
//! nodes that the vendor added to its graph since the last look.
use crate::{Handle, VendorError};
use std::collections::HashSet;
use std::ffi::c_int;
use super::{CAPTURE_MODE_THREAD_LOCAL, CallMap, DriverRuntime, lock};
use crate::checks::book::CaptureBook;

impl DriverRuntime {
    /// Begin a thread-local stream capture. Refused with [`VendorError::INVALID_VALUE`], before any
    /// vendor call, while one is open.
    pub fn begin_capture(&mut self) -> Result<(), VendorError> {
        if !self.device_free.begin_capture() {
            return Err(VendorError::INVALID_VALUE);
        }
        if let Err(e) = self.bind_device() {
            self.device_free.end_capture();
            return Err(e);
        }
        // SAFETY: `self.stream` is live.
        let s = VendorError::check(unsafe {
            (self.sym.stream_begin_capture)(self.stream, CAPTURE_MODE_THREAD_LOCAL)
        });
        if s.is_ok() {
            lock(&self.pending_calls).clear();
            lock(&self.pending_blobs).clear();
        } else {
            self.device_free.end_capture();
        }
        s
    }

    /// Mark the capture closed and clear its branch state, unless either stream still captures
    /// after an end call (one made from a thread other than the one that began it ends nothing). A
    /// failed query, or one that leaves the status unwritten, counts as capturing, so copies stay
    /// refused and nothing is freed. Returns whether the capture is closed.
    pub(super) fn close_capture(&self) -> bool {
        let idle = |h: Handle| {
            let (mut status, mut id, mut graph): (c_int, u64, Handle) =
                (-1, 0, std::ptr::null_mut());
            // SAFETY: `h` is one of this runtime's live streams; the outputs are valid; null skips the dependency
            // arrays.
            let s = unsafe {
                (self.sym.stream_get_capture_info)(
                    h,
                    &mut status,
                    &mut id,
                    &mut graph,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                )
            };
            s == 0 && status == 0
        };
        // Both streams: stream 1 may have joined the capture.
        let closed = idle(self.stream) && idle(self.side);
        if closed {
            // The next capture begins with an empty book. A record made inside this one is an edge
            // of its graph, not a record that completes.
            let ended = std::mem::replace(&mut *lock(&self.capture), CaptureBook::new());
            let mut events = lock(&self.events);
            for at in (0..events.handles.len()).filter(|&at| ended.may_wait(at)) {
                events.book.recorded(at, false);
            }
            drop(events);
            self.device_free.end_capture();
        }
        closed
    }

    /// The open capture's attested nodes, sorted by node handle.
    #[cfg(test)]
    pub(crate) fn pending_calls_sorted(&self) -> Vec<(usize, (bool, u64))> {
        let mut v: Vec<_> = lock(&self.pending_calls)
            .iter()
            .map(|(&h, &e)| (h, e))
            .collect();
        v.sort_unstable();
        v
    }

    pub(super) fn raw_graph_nodes(&self, graph: Handle) -> Result<Vec<Handle>, VendorError> {
        let mut n: usize = 0;
        // SAFETY: `graph` is live; a null list asks for the count alone.
        VendorError::check(unsafe {
            (self.sym.graph_get_nodes)(graph, std::ptr::null_mut(), &mut n)
        })?;
        let (mut nodes, mut w) = (vec![std::ptr::null_mut(); n], n);
        if n > 0 {
            // SAFETY: `graph` is live; `nodes` has `n` writable slots.
            VendorError::check(unsafe {
                (self.sym.graph_get_nodes)(graph, nodes.as_mut_ptr(), &mut w)
            })?;
            nodes.truncate(w);
        }
        Ok(nodes)
    }

    /// **Run recording call `f` inside the open capture**: the nodes it added are attested with
    /// `(is_kernel, ordinal)`, the ordinal being this call's position among the capture's recording
    /// calls (0 at the capture's begin). Returns the added nodes and the ordinal. Only a call that
    /// took effect consumes an ordinal, so the ordinals of a capture's recorded calls are exactly
    /// 0, 1, 2, ... in call order. A call that took effect but added no node is refused and the
    /// capture is lost: its end is refused and makes no graph.
    pub(crate) fn record_capture_nodes(
        &self,
        is_kernel: bool,
        f: impl FnOnce() -> Result<(), VendorError>,
    ) -> Result<(Vec<Handle>, u64), VendorError> {
        let mut map = lock(&self.pending_calls);
        let added = self.new_capture_nodes(&map, is_kernel, f)?;
        // A call that took effect but added no node would be skipped by every replay of the graph:
        // refused, and the capture's end makes no graph (`end_capture_with`).
        let Some(call) = lock(&self.capture).took_effect(added.len()) else {
            return Err(VendorError::INVALID_VALUE);
        };
        for &h in &added {
            map.insert(h as usize, (is_kernel, call));
        }
        Ok((added, call))
    }

    /// The graph of the capture open on `stream`, and the one node behind which the stream's next
    /// call goes. No node: the vendor names none or several.
    fn capture_end(&self, stream: Handle) -> Result<(Handle, Option<Handle>), VendorError> {
        let (mut st, mut id, mut g): (c_int, u64, Handle) = (0, 0, std::ptr::null_mut());
        let (mut ends, mut n): (*const Handle, usize) = (std::ptr::null(), 0);
        // SAFETY: `stream` is one of this runtime's live streams; output pointers are valid.
        VendorError::check(unsafe {
            (self.sym.stream_get_capture_info)(stream, &mut st, &mut id, &mut g, &mut ends, &mut n)
        })?;
        if st != 1 || g.is_null() {
            return Err(VendorError::INVALID_VALUE);
        }
        // SAFETY: the vendor's list has `n` handles and stays until the stream's next call, which comes after this read.
        let end = (n == 1 && !ends.is_null()).then(|| unsafe { *ends });
        Ok((g, end))
    }

    /// Run `f` inside the open capture; the graph nodes it added. `known`: the nodes of the
    /// capture's recording calls so far.
    ///
    /// **A launch of ours adds one node, and then a stream of the capture ends in a node that no
    /// call before it added.** So its node is known without a question about the whole graph, which
    /// has thousands and which the vendor goes through even to count them. Should a launch add a
    /// second node, nobody names that one, and the read-back of the ended capture refuses the
    /// graph, as it refuses a wrong name: it lists every node.
    fn new_capture_nodes(
        &self,
        known: &CallMap,
        is_kernel: bool,
        f: impl FnOnce() -> Result<(), VendorError>,
    ) -> Result<Vec<Handle>, VendorError> {
        let refused = |_| VendorError::INVALID_VALUE;
        let (g, _) = self.capture_end(self.stream)?;
        if is_kernel {
            f()?;
            let is_new = |h: &Handle| !known.contains_key(&(*h as usize));
            let ends = [self.stream, self.side].into_iter();
            let mut ends = ends.filter_map(|s| self.capture_end(s).ok()?.1);
            if let Some(h) = ends.find(is_new) {
                return Ok(vec![h]);
            }
            let after = self.raw_graph_nodes(g).map_err(refused)?;
            return Ok(after.into_iter().filter(is_new).collect());
        }
        let before = self.raw_graph_nodes(g).map_err(refused)?;
        // A set, so a call costs what the graph has, not its square.
        let before: HashSet<usize> = before.into_iter().map(|h| h as usize).collect();
        f()?;
        let after = self.raw_graph_nodes(g).map_err(refused)?;
        let is_new = |h: &Handle| !before.contains(&(*h as usize));
        Ok(after.into_iter().filter(is_new).collect())
    }
}
