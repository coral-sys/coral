//! **The read-back of a captured graph** on the shared runtime: its node handles (read once,
//! cached), each node's kind and launch against the kernel registry, and its
//! dependency edges. A graph's read-back runs before its first launch, which releases its template
//! (`DriverRuntime::graph_launch`).
use super::*;
use crate::{LibNode, MemsetNodeParams, NODE_TYPE_KERNEL, NODE_TYPE_MEMSET};
use coral_tcb::digest::sha256;
use std::ptr::with_exposed_provenance_mut;

/// Node `i` of the list, as the driver's handle.
fn node_at(ns: &NodeList, i: u64) -> Result<Handle, VendorError> {
    let node = ns
        .as_slice()
        .get(idx(i))
        .ok_or(VendorError::INVALID_VALUE)?;
    Ok(with_exposed_provenance_mut(*node))
}

impl GetEdges {
    /// **Every dependency edge of `graph`**, as the vendor lists it: from node, to node, and its
    /// type. Edge data of no known type is an error, and so is a second query that lists another
    /// number of edges than the first.
    ///
    /// # Safety
    /// `graph` is a live graph of the vendor whose query this is.
    pub unsafe fn read(
        self,
        graph: Handle,
    ) -> Result<Vec<(Handle, Handle, EdgeType)>, VendorError> {
        let query = |from: *mut Handle,
                     to: *mut Handle,
                     data: *mut CuGraphEdgeData,
                     n: &mut usize|
         -> Status {
            // SAFETY: `graph` is live; `from`, `to` and `data` are all null (a count query) or each hold `*n`
            // writable slots.
            unsafe {
                match self {
                    GetEdges::WithData(f) => f(graph, from, to, data.cast(), n),
                    GetEdges::Plain(f) => f(graph, from, to, n),
                }
            }
        };
        let mut n: usize = 0;
        VendorError::check(query(
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            &mut n,
        ))?;
        if n == 0 {
            return Ok(Vec::new());
        }
        let (mut from, mut to) = (vec![std::ptr::null_mut(); n], vec![std::ptr::null_mut(); n]);
        let (mut data, mut w) = (vec![CuGraphEdgeData::default(); n], n);
        VendorError::check(query(
            from.as_mut_ptr(),
            to.as_mut_ptr(),
            data.as_mut_ptr(),
            &mut w,
        ))?;
        if w != n {
            return Err(VendorError::INVALID_VALUE);
        }
        let plain = matches!(self, GetEdges::Plain(_));
        from.iter()
            .zip(&to)
            .zip(&data)
            .map(|((&f, &t), d)| {
                let kind = if plain {
                    Some(EdgeType::Plain)
                } else {
                    d.kind()
                };
                kind.map(|kind| (f, t, kind))
                    .ok_or(VendorError::INVALID_VALUE)
            })
            .collect()
    }
}

impl DriverRuntime {
    /// **Run `f` on the node handles of the captured graph at index `at` (read once and cached),
    /// the attested call of each node, its blob records and the template graph**, under the graph
    /// table's lock: nothing is cloned per call, so a read-back of `L` nodes costs `O(L)`, not
    /// `O(L^2)`. Refused once the graph's first launch released its template (`graph_launch`), and
    /// when the enumeration lists a node twice or misses a node a recording call added.
    fn with_graph<T>(
        &self,
        at: usize,
        f: impl FnOnce(&NodeList, &CallMap, &BlobMap, Handle) -> Result<T, VendorError>,
    ) -> Result<T, VendorError> {
        let mut gs = lock(&self.graphs);
        if !gs.book.has_template(at) {
            return Err(VendorError::INVALID_VALUE);
        }
        let g = gs.rows.get_mut(at).ok_or(VendorError::INVALID_VALUE)?;
        if g.nodes.is_none() {
            let ns = self.raw_graph_nodes(g.graph)?;
            let ns: Vec<usize> = ns.into_iter().map(|h| h as usize).collect();
            let order = rising(ns.len(), |i| ns[i]);
            let calls: Vec<usize> = g.call_nodes.keys().copied().collect();
            // The enumeration lists each node once and every node a recording call added: a node
            // dropped or listed twice at read-back is refused, so no attested call goes missing and
            // none is counted twice.
            g.nodes = NodeList::of(ns, order).filter(|l| l.has_all(&calls));
        }
        let nodes = g.nodes.as_ref().ok_or(VendorError::INVALID_VALUE)?;
        f(nodes, &g.call_nodes, &g.blob_nodes, g.graph)
    }
    /// **The dependency edges of captured graph `exec`**, each with its type ([`EdgeInfo`]). `from`
    /// and `to` are indices into the node enumeration [`DriverRuntime::graph_nodes`]
    /// uses (read once per graph and cached). On CUDA each edge's kind is
    /// its `CUgraphEdgeData` ([`crate::CuGraphEdgeData::kind`]); edge data of no known kind is an
    /// error, never read as a kind. HIP's query has no edge data: every HIP edge reads as
    /// [`EdgeType::Plain`] (assumption `graph-edges`). An edge naming a node outside the
    /// enumeration is an error, never dropped.
    pub fn graph_edges(&mut self, exec: GraphHandle) -> Result<Vec<EdgeInfo>, VendorError> {
        let place = self.graph_at(exec)?;
        self.bind_device()?;
        self.with_graph(place, |ns, _, _, graph| {
            // SAFETY: `graph` is live: its template is released only by the first launch or the
            // destroy, both behind `&mut self`.
            let edges = unsafe { self.sym.graph_get_edges.read(graph) }?;
            let ends = edges.iter().map(|&(f, t, _)| (f as usize, t as usize));
            let (from, to): (Vec<usize>, Vec<usize>) = ends.unzip();
            let places = ns.edges(&from, &to).ok_or(VendorError::INVALID_VALUE)?;
            let with = places.into_iter().zip(edges);
            Ok(with
                .map(|(e, (_, _, kind))| EdgeInfo {
                    from: e.from,
                    to: e.to,
                    kind,
                })
                .collect())
        })
    }
    /// The vendor's edge query, for a binding that reads a captured graph before it instantiates it
    /// ([`GetEdges::read`]).
    pub fn edge_query(&self) -> GetEdges {
        self.sym.graph_get_edges
    }
    /// **The recording call of each node of the open capture**, by node handle: the call's ordinal
    /// in the capture.
    pub fn captured_calls(&self) -> HashMap<usize, u64> {
        lock(&self.pending_calls)
            .iter()
            .map(|(&node, &(_, call))| (node, call))
            .collect()
    }
    /// Node `node`'s info, checked against its attested
    /// call, its kernel's registration and its blob records.
    ///
    /// # Safety
    /// `node` is a live node of a graph this runtime captured, `calls` and `blobs` are that graph's
    /// records, `K` mirrors the vendor's kernel-node params struct and `read` reads its fields.
    unsafe fn read_node<K>(
        &self,
        node: Handle,
        calls: &CallMap,
        blobs: &BlobMap,
        mut params: K,
        read: impl FnOnce(&K) -> (*mut Handle, Handle, [u32; 3], [u32; 3], u32),
    ) -> Result<NodeInfo, VendorError> {
        let attested = calls.get(&(node as usize)).copied();
        let none = |kind, call| NodeInfo {
            kind,
            call,
            func: 0,
            grid: [0; 3],
            block: [0; 3],
            shared_mem: 0,
        };
        if let Some((false, call)) = attested {
            // SAFETY: `node` is live.
            let what = unsafe { self.lib_node(node) }?;
            return Ok(none(NodeKind::Lib(what), Some(call)));
        }
        let mut ty: c_int = -1;
        // SAFETY: `node` is live; `params` is the vendor's tail-padded params struct.
        VendorError::check(unsafe { (self.sym.graph_node_get_type)(node, &mut ty) })?;
        let kind = NodeKind::try_from(ty).map_err(|_| VendorError::NOT_SUPPORTED)?;
        if kind != NodeKind::Kernel {
            return Ok(none(kind, None));
        }
        // A kernel node must come from a recording launch of this runtime: its identity is that
        // call, never words read from its argument slots.
        let Some((true, call)) = attested else {
            return Err(VendorError::INVALID_VALUE);
        };
        VendorError::check(unsafe {
            (self.sym.graph_kernel_node_get_params)(node, (&mut params as *mut K).cast())
        })?;
        let (args, func, grid, block, shared_mem) = read(&params);
        // A function that no launch here ran is no recorded call's.
        let (cooperative, cluster) = {
            let ks = lock(&self.kernels);
            let named = ks.rows.iter().position(|k| k.function == func);
            named
                .filter(|&at| ks.registry.agreed(at).is_some())
                .and_then(|at| ks.rows.get(at))
                .map(|k| (k.cooperative, k.cluster.set))
                .ok_or(VendorError::INVALID_VALUE)?
        };
        // A node launches cooperatively exactly when its kernel was registered cooperative: a
        // cooperative kernel's node without the attribute would replay without the vendor's
        // co-residency refusal.
        if let Some(get) = self.sym.graph_kernel_node_get_attribute {
            let mut v = [0u64; 8];
            // SAFETY: `node` is a live kernel node; `v` is the vendor's 64-byte value union.
            VendorError::check(unsafe { get(node, ATTR_COOPERATIVE, &mut v) })?;
            if (v[0] & 0xffff_ffff != 0) != cooperative {
                return Err(VendorError::INVALID_VALUE);
            }
            // SAFETY: `node` is a live kernel node.
            if !unsafe { cluster::node_cluster_ok(get, node, cluster) } {
                return Err(VendorError::INVALID_VALUE);
            }
        } else if cooperative || cluster.is_some() {
            return Err(VendorError::INVALID_VALUE);
        }
        if args.is_null() {
            return Err(VendorError::INVALID_VALUE);
        }
        for &(slot, len, digest) in blobs.get(&(node as usize)).into_iter().flatten() {
            // SAFETY: this node's launch pushed slot `slot` as a blob of `len` bytes, checked against the kernel's
            // parameter size, so the node's argument array holds that slot and `len` readable bytes there.
            let b = unsafe { read_kernel_param_bytes(args, slot, len) }
                .ok_or(VendorError::INVALID_VALUE)?;
            if sha256(&b) != digest {
                return Err(VendorError::INVALID_VALUE);
            }
        }
        Ok(NodeInfo {
            kind,
            call: Some(call),
            func: func as u64,
            grid,
            block,
            shared_mem,
        })
    }

    /// What node `node` of a library call is, as the driver says ([`LibNode`]).
    ///
    /// # Safety
    /// `node` is a live node.
    unsafe fn lib_node(&self, node: Handle) -> Result<LibNode, VendorError> {
        let Some(get_memset) = self.sym.graph_memset_node_get_params else {
            return Ok(LibNode::Unread);
        };
        let mut ty: c_int = -1;
        // SAFETY: `node` is live (the caller's contract).
        VendorError::check(unsafe { (self.sym.graph_node_get_type)(node, &mut ty) })?;
        match ty {
            NODE_TYPE_KERNEL => Ok(LibNode::Kernel),
            NODE_TYPE_MEMSET => {
                let mut set = MemsetNodeParams::default();
                // SAFETY: `node` is a live memset node; `set` is one writable params struct.
                VendorError::check(unsafe { get_memset(node, &mut set) })?;
                let bytes = set.bytes().ok_or(VendorError::INVALID_VALUE)?;
                Ok(LibNode::Memset {
                    at: set.dst,
                    bytes,
                    rows: set.height as u64,
                })
            }
            other => Ok(LibNode::Other(other)),
        }
    }

    /// **Every parameter of kernel node `i` of captured graph `exec`**: the node's kernel's
    /// parameter table (`Registry::sizes`) and each parameter's bytes in the node at its size,
    /// parameter after parameter. Refused for a node that is no kernel node, a vendor-library node,
    /// a function no kernel here registered, a kernel with no parameter table, a null list, or a
    /// null parameter.
    /// # Safety
    /// Same as `graph_nodes`.
    pub unsafe fn graph_node_params<K>(
        &mut self,
        exec: GraphHandle,
        i: u64,
        mut params: K,
        read: impl FnOnce(&K) -> (*mut Handle, Handle, [u32; 3], [u32; 3], u32),
    ) -> Result<(Vec<u32>, Vec<u8>), VendorError> {
        let at = self.graph_at(exec)?;
        self.bind_device()?;
        self.with_graph(at, |ns, calls, _, _| {
            let node = node_at(ns, i)?;
            if let Some((false, _)) = calls.get(&(node as usize)) {
                return Err(VendorError::INVALID_VALUE);
            }
            let mut ty: c_int = -1;
            // SAFETY: `node` is live.
            VendorError::check(unsafe { (self.sym.graph_node_get_type)(node, &mut ty) })?;
            if !matches!(NodeKind::try_from(ty), Ok(NodeKind::Kernel)) {
                return Err(VendorError::INVALID_VALUE);
            }
            // SAFETY: `node` is a live kernel node; `params` is the vendor's tail-padded params struct.
            VendorError::check(unsafe {
                (self.sym.graph_kernel_node_get_params)(node, (&mut params as *mut K).cast())
            })?;
            let (args, func, ..) = read(&params);
            let ks = lock(&self.kernels);
            let named = ks.rows.iter().position(|k| k.function == func);
            let sizes: Vec<u32> = named
                .and_then(|at| ks.registry.sizes(at))
                .and_then(|s| s.iter().map(|&n| u32::try_from(n).ok()).collect())
                .ok_or(VendorError::INVALID_VALUE)?;
            drop(ks);
            // Refused for a kernel without parameters too: a null list does not show that the node
            // has none.
            if args.is_null() {
                return Err(VendorError::INVALID_VALUE);
            }
            let mut bytes = Vec::with_capacity(sizes.iter().map(|&n| n as usize).sum());
            for (slot, &n) in sizes.iter().enumerate() {
                // SAFETY: the node's kernel has parameter `slot` of `n` bytes (its table, which every launch
                // of it was checked against), so the node's argument
                // array holds that slot and `n` readable bytes there.
                let b = unsafe { read_kernel_param_bytes(args, slot, n as usize) }
                    .ok_or(VendorError::INVALID_VALUE)?;
                bytes.extend_from_slice(&b);
            }
            Ok((sizes, bytes))
        })
    }

    /// The info of every node of captured graph `exec`, in the order of the enumeration, in time
    /// linear in the nodes.
    /// # Safety
    /// `K` mirrors the vendor's kernel-node params struct.
    pub unsafe fn graph_nodes<K: Copy>(
        &mut self,
        exec: GraphHandle,
        params: K,
        read: impl Fn(&K) -> (*mut Handle, Handle, [u32; 3], [u32; 3], u32),
    ) -> Result<Vec<NodeInfo>, VendorError> {
        let at = self.graph_at(exec)?;
        self.bind_device()?;
        self.with_graph(at, |ns, calls, blobs, _| {
            let nodes = ns.as_slice().iter();
            nodes
                .map(|&n| {
                    let n = with_exposed_provenance_mut(n);
                    unsafe { self.read_node(n, calls, blobs, params, &read) }
                })
                .collect()
        })
    }
}
