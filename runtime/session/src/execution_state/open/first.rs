//! **The first state of a session holds** what every later one has to: from what verified startup
//! says of the stores, the path and the engine.
use super::*;

verus! {

/// `stores_right` of an engine that `check_cache_stores` passed. `of`: the store of each cache;
/// `plans`: as they were checked, and as the path has them.
proof fn lemma_stores_fit<O: OpList, R: StepRule<O>, U>(
    h: EngineHandle<O, R>,
    of: Seq<usize>,
    stores: (Seq<StoreShape>, Seq<int>),
    plans: (Seq<PlanOpened<U>>, Seq<PlanOpened<U>>),
)
    requires
        units_fit(h.chain_stores(), stores.0) && stores.1 == of.map_values(|s: usize| s as int),
        caches_right(h.chain_stores(), stores.0, of, plans.0),
        plans.1.len() == plans.0.len() && forall|q: int|
            0 <= q < plans.1.len() ==> (#[trigger] plans.1[q]).spec_table_places()
                == plans.0[q].spec_table_places() && plans.1[q].spec_plan_invocation_kind()
                == plans.0[q].spec_plan_invocation_kind(),
    ensures
        stores_right(h, stores, plans.1),
{
    let s = h.chain_stores();
    reveal(caches_right);
    assert forall|c: int| 0 <= c < stores.1.len() implies chain_at(
        s,
        table_of(stores, c),
        #[trigger] stores.1[c],
    ) by {
        assert(cache_at(s, stores.0, of[c]));
    }
    assert forall|q: int| 0 <= q < plans.1.len() implies plan_cells_match_kind(
        s,
        stores.0,
        #[trigger] plans.1[q],
    ) by {
        assert(plans.1[q].spec_table_places() == plans.0[q].spec_table_places()
            && plan_cells_match_kind(s, stores.0, plans.0[q]));
    }
    reveal(stores_right);
}

/// **No state is in the units yet, and none is in the store.**
proof fn lemma_first_followed<S: RequestStores>(
    own: StoresWithHistories<S>,
    there: StatesStoreHalf,
    name: Loc,
    n: nat,
)
    requires
        there.name() == name && no_state_in(there.seen()) && (there.seen() is Some ==> own.follows(
            |c: StoreCell| None,
        )),
        own.recorded_actions().len() == 1 && own.recorded_actions().last() is None,
    ensures
        own_followed(own, there, name, n),
{
    reveal(no_state_in);
    if let Some(u) = there.seen() {
        let none = |c: StoreCell| None;
        assert(no_steps_added(none, state_cells(u))) by {
            reveal(no_steps_added);
        }
        own.lemma_follows(none, state_cells(u));
        assert(states_below(u, n)) by {
            reveal(states_below);
        }
        // No record was told of a unit yet.
        assert(recorded_words_stamped::<S>(Seq::empty(), u)) by {
            reveal(recorded_words_stamped);
        }
        lemma_stamped_silent::<S>(Seq::empty(), own.recorded_actions(), u);
    }
}

/// What `note_collected` asks of such an engine.
pub(super) proof fn lemma_engine_inv<P: PageReusePolicy, O: OpList, R: StepRule<O>, W>(
    h: EngineHandle<O, R>,
    policy: Decides<P>,
    d: Delivery<R::ReqState, W>,
)
    requires
        engine_ready(h, policy, d, 0),
    ensures
        h.inv() && h.finished_record_count() == 0,
{
    reveal(engine_ready);
}

/// **The load was waited for**: the engine is as it was, with one record finished. `h`: before
/// `note_collected` and after it.
pub(super) proof fn lemma_engine_noted<P: PageReusePolicy, O: OpList, R: StepRule<O>, W>(
    h: (EngineHandle<O, R>, EngineHandle<O, R>),
    policy: Decides<P>,
    d: Delivery<R::ReqState, W>,
)
    requires
        engine_ready(h.0, policy, d, 0),
        h.1.inv() && h.1.finished_record_count() <= 1 && h.1.broken() == h.0.broken() && h.1.name()
            == h.0.name() && h.1.states_name() == h.0.states_name(),
        h.1.steps() == h.0.steps() && h.1.outputs() == h.0.outputs() && h.1.rule() == h.0.rule()
            && h.1.taken() == h.0.taken(),
        h.1.names_stay(h.0),
    ensures
        engine_ready(h.1, policy, d, 1),
{
    reveal(engine_ready);
    h.1.lemma_none_goes_on(h.0);
}

/// **`own_opened`, of the stores that `own_stores` gave**: verified startup found their tables in
/// each plan.
proof fn lemma_own_opened<'a, L: SessionLibrary, F: CheckpointFormat, B: Backend, K: HostKernel<B>>(
    own: StoresWithHistories<DriverListOf<L>>,
    o: OpenedPlans<K::Unit>,
    v: VerifiedDeployment<'a, L>,
    k: K,
    load: int,
    ck: (Seq<CheckpointFile<F>>, Seq<[u8; 32]>),
    leaves: (LinksV, LeafShapes),
)
    requires
        plans_opened::<F, L, B, K>(o, v, k, load, ck, leaves),
        <L::Kinds as PlacedList>::fits(v.raw(), v.keys().parts, own.drivers().units()),
        own.plans()@.len() == v.raw().plans@.len(),
        forall|q: int|
            0 <= q < v.raw().plans@.len() ==> #[trigger] own.plans()@[q]
                == units_per_request_by_store(
                <L::Kinds as PlacedList>::tables(v.raw(), v.keys().parts, q),
            ),
    ensures
        own_opened::<L::Kinds, K::Unit>(
            v.raw(),
            v.keys().parts,
            own.drivers().units(),
            own.plans(),
            o.spec_plans(),
        ),
{
    reveal(plans_opened);
    assert forall|q: int| 0 <= q < o.spec_plans().len() implies own.plans()@[q]
        == units_per_request_by_store(<L::Kinds as PlacedList>::tables(v.raw(), v.keys().parts, q))
        && tables_opened::<L::Kinds, K::Unit>(
        v.raw(),
        v.keys().parts,
        #[trigger] o.spec_plans()[q],
        q,
    ) by {
        assert(plan_opened::<L, B, K>(o.spec_plans()[q], v, k, leaves.0, o.spec_hosts(), q));
        reveal(plan_opened);
    }
    reveal(own_opened);
}

/// **What the first state says of the stores**: they are as `own0` was, after a record that touched
/// none. Verified startup found their tables. And the store of the states follows units that hold
/// nothing.
proof fn lemma_first_own<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    s: ExecutionState<'a, P, L, R, F, B, K, W>,
    own0: StoresWithHistories<DriverListOf<L>>,
    asked: VerifiedStartup<'a, L, R, F, B, K>,
)
    requires
        own_new(asked, own0) && s.path.startup().served() == asked.served(),
        s.own.right() && s.own.drivers() == own0.drivers() && s.own.plans() == own0.plans()
            && s.own.recorded_actions() == own0.recorded_actions() + skipped::<DriverListOf<L>>(1),
        s.recurrent_states.name() == s.handle.states_name() && no_state_in(
            s.recurrent_states.seen(),
        ) && (s.recurrent_states.seen() is Some ==> s.own.follows(|c: StoreCell| None)),
        startup_facts_hold(s.path.startup()),
    ensures
        own_right(s.own, 1, 1, false) && s.own.recorded_actions()[0] is None,
        own_opened::<L::Kinds, K::Unit>(
            asked.served().raw(),
            asked.served().keys().parts,
            s.own.drivers().units(),
            s.own.plans(),
            s.path.startup().spec_opened_plans().spec_plans(),
        ),
        own_followed(
            s.own,
            s.recurrent_states,
            s.handle.states_name(),
            s.handle.steps().step_graph().steps.len(),
        ),
{
    let op = s.path.startup();
    lemma_keeps(own0);
    lemma_first_followed(
        s.own,
        s.recurrent_states,
        s.handle.states_name(),
        s.handle.steps().step_graph().steps.len(),
    );
    lemma_own_opened::<L, F, B, K>(
        s.own,
        op.spec_opened_plans(),
        op.served(),
        op.host_kernel(),
        op.opened_from().load_plan as int,
        (op.opened_from().files, op.opened_from().pins),
        (
            R::links(op.step_rule().words()),
            leaf_shapes::<L::Ops, R>(op.step_rule(), op.opened_from().row_shape),
        ),
    );
}

/// **`opened`, from its parts**: the path (`path_ready`), the engine (`engine_ready`), and what
/// `ExecutionState::open` puts beside them. `seen`: what the open saw of the path, and a run
/// without a step.
proof fn lemma_opened<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    s: ExecutionState<'a, P, L, R, F, B, K, W>,
    seen: (OpenedPathStates<B, K>, Served),
    asked: VerifiedStartup<'a, L, R, F, B, K>,
    stores: (Seq<StoreShape>, Seq<usize>),
)
    requires
        path_ready(s.path, seen.0, asked, (stores.0, stores.1.map_values(|s: usize| s as int))),
        engine_ready(s.handle, s.policy, s.delivery, 1),
        caches_right(
            s.handle.chain_stores(),
            stores.0,
            stores.1,
            asked.spec_opened_plans().spec_plans(),
        ) && units_fit(s.handle.chain_stores(), stores.0),
        first_known(s, seen.1, asked),
        own_right(s.own, 1, 1, false) && s.own.recorded_actions()[0] is None && own_followed(
            s.own,
            s.recurrent_states,
            s.handle.states_name(),
            s.handle.steps().step_graph().steps.len(),
        ),
        own_opened::<L::Kinds, K::Unit>(
            s.path.view().opened.1.raw,
            s.path.view().opened.1.keys.parts,
            s.own.drivers().units(),
            s.own.plans(),
            s.path.view().opened.0.spec_plans(),
        ),
    ensures
        opened(s, opened_with(seen.0, seen.1)),
{
    // Nothing here reads what this says of each output.
    hide(load_alone_read);
    let p = s.path.view();
    assert(stores_right(s.handle, p.stores, p.opened.0.spec_plans())) by {
        reveal(path_ready);
        lemma_stores_fit(
            s.handle,
            stores.1,
            p.stores,
            (asked.spec_opened_plans().spec_plans(), p.opened.0.spec_plans()),
        );
    }
    reveal(path_ready);
    reveal(engine_ready);
    reveal(own_stores_match_records);
    reveal(opened);
}

/// A path that is ready is over the deployment that was asked.
proof fn lemma_first_served<
    'a,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
>(
    path: PathParts<'a, L, R, F, B, K>,
    seen: OpenedPathStates<B, K>,
    asked: VerifiedStartup<'a, L, R, F, B, K>,
    stores: (Seq<StoreShape>, Seq<usize>),
)
    requires
        path_ready(path, seen, asked, (stores.0, stores.1.map_values(|s: usize| s as int))),
    ensures
        path.startup().served() == asked.served(),
{
    reveal(path_ready);
}

/// The library's own stores after the load (`lemma_first_own`), under the names that the path has
/// for the plans.
proof fn lemma_first_stores<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    s: ExecutionState<'a, P, L, R, F, B, K, W>,
    own0: StoresWithHistories<DriverListOf<L>>,
    asked: VerifiedStartup<'a, L, R, F, B, K>,
)
    requires
        own_new(asked, own0) && s.path.startup().served() == asked.served(),
        s.own.right() && s.own.drivers() == own0.drivers() && s.own.plans() == own0.plans()
            && s.own.recorded_actions() == own0.recorded_actions() + skipped::<DriverListOf<L>>(1),
        s.recurrent_states.name() == s.handle.states_name() && no_state_in(
            s.recurrent_states.seen(),
        ) && (s.recurrent_states.seen() is Some ==> s.own.follows(|c: StoreCell| None)),
        startup_facts_hold(s.path.startup()),
    ensures
        own_right(s.own, 1, 1, false) && s.own.recorded_actions()[0] is None && own_followed(
            s.own,
            s.recurrent_states,
            s.handle.states_name(),
            s.handle.steps().step_graph().steps.len(),
        ),
        own_opened::<L::Kinds, K::Unit>(
            s.path.view().opened.1.raw,
            s.path.view().opened.1.keys.parts,
            s.own.drivers().units(),
            s.own.plans(),
            s.path.view().opened.0.spec_plans(),
        ),
{
    lemma_first_own::<P, L, R, F, B, K, W>(s, own0, asked);
    s.path.lemma_view_opened();
}

/// **The first state holds the invariant**: from its parts, and the library's own stores as they
/// were before the load, `own0`.
pub(super) proof fn lemma_first_holds<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    s: ExecutionState<'a, P, L, R, F, B, K, W>,
    seen: (OpenedPathStates<B, K>, Served),
    own0: StoresWithHistories<DriverListOf<L>>,
    asked: VerifiedStartup<'a, L, R, F, B, K>,
    stores: (Seq<StoreShape>, Seq<usize>),
)
    requires
        path_ready(s.path, seen.0, asked, (stores.0, stores.1.map_values(|s: usize| s as int))),
        engine_ready(s.handle, s.policy, s.delivery, 1),
        caches_right(
            s.handle.chain_stores(),
            stores.0,
            stores.1,
            asked.spec_opened_plans().spec_plans(),
        ) && units_fit(s.handle.chain_stores(), stores.0),
        first_known(s, seen.1, asked) && own_new(asked, own0),
        s.own.right() && s.own.drivers() == own0.drivers() && s.own.plans() == own0.plans()
            && s.own.recorded_actions() == own0.recorded_actions() + skipped::<DriverListOf<L>>(1),
        s.recurrent_states.name() == s.handle.states_name() && no_state_in(
            s.recurrent_states.seen(),
        ) && (s.recurrent_states.seen() is Some ==> s.own.follows(|c: StoreCell| None)),
        startup_facts_hold(s.path.startup()),
    ensures
        s.holds(),
{
    hide(load_alone_read);
    hide(first_known);
    lemma_first_served(s.path, seen.0, asked, stores);
    lemma_first_stores::<P, L, R, F, B, K, W>(s, own0, asked);
    lemma_opened(s, seen, asked, stores);
    lemma_open_holds::<P, L, R, F, B, K, W>(s, opened_with(seen.0, seen.1));
}

/// **`open_right` of a session that opened**, from its invariant, its path (`path_ready`), its
/// engine (`engine_ready`) and the numbers of `options`. This is a lemma of its own to help the
/// solver: two large definitions are revealed in it, and not in the body of the open.
pub(super) proof fn lemma_open_right<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    s: ExecutionState<'a, P, L, R, F, B, K, W>,
    front: SubmissionSender<W>,
    seen: OpenedPathStates<B, K>,
    asked: VerifiedStartup<'a, L, R, F, B, K>,
    devs: Seq<B>,
    options: SessionOptions,
)
    requires
        s.holds() && s.running() && s.collected() == 1 && s.served_by(front),
        path_ready(
            s.path,
            seen,
            asked,
            (options.sizes.stores.0@, options.sizes.stores.1@.map_values(|s: usize| s as int)),
        ),
        engine_ready(s.handle, s.policy, s.delivery, 1),
        same_devices(devs, s.devices()),
        as_allowed(
            asked.served().raw().devices@,
            options.sizes.depth as nat,
            R::links(asked.step_rule().words()),
            options.multi_gpu_limits,
        ),
        s.path.view().depth == options.sizes.depth && s.path.view().sides.arena().limit()
            == options.sizes.limit && numbers_kept(s.path.view().tables) == numbers_asked(
            options.sizes.tables@,
        ),
        options.codec is Int && s.engine().steps().schema().input_form.codec == options.codec
            && s.number() == options.session.value(),
        s.delivery.emitter().numbers() == (EmitterLimits {
            max_live_requests: options.live,
            queue_capacity: options.queue,
            max_request_tokens: options.max_request_tokens,
            salt: options.salt,
        }),
        s.spec_max_request_steps() == options.max_request_tokens && s.submitted() == Map::<
            ReqId,
            ReqInput,
        >::empty(),
        forall|q: int|
            0 <= q < asked.spec_opened_plans().spec_plans().len() ==> plan_covers_request_length(
                (#[trigger] asked.spec_opened_plans().spec_plans()[q]).spec_table_places().cells@,
                options.max_request_tokens,
            ),
        retention_windows_valid(
            s.engine().steps().schema(),
            options.sizes.stores.0@,
            options.retained_steps_by_store@,
            asked.spec_opened_plans().spec_plans(),
        ),
    ensures
        open_right(asked, devs, options, Ok((s, front))),
{
    reveal(path_ready);
    assert(s.history().len() == 0) by {
        reveal(engine_ready);
    }
    // The path has the plans that were asked for, but for the units of the host's work.
    s.path.lemma_view_opened();
    lemma_windows_kept_of(
        s.engine().steps().schema(),
        options.sizes.stores.0@,
        options.retained_steps_by_store@,
        (asked.spec_opened_plans().spec_plans(), s.startup().spec_opened_plans().spec_plans()),
    );
    let (has, asked_for) = (s.settings(), options.asked());
    assert(has.tables == asked_for.tables && has.stores.1 =~= asked_for.stores.1 && has.stores
        == asked_for.stores);
    reveal(open_right);
}

} // verus!
