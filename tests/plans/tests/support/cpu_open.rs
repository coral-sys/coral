//! What a test needs to open the engine's session on the CPU backend: its kernels, and the words of
//! a refusal.
use coral_runtime_session::execution_state::calls::SessionRefused;
use coral_simulated_driver::device::KernelTable;

/// The CPU's kernels, each under the digest of its code, which its launches name.
pub fn table() -> KernelTable {
    coral_cpu_kernels::table().expect("the kernels")
}

/// Why the session did not open.
pub fn refused(e: &SessionRefused) -> String {
    match e {
        SessionRefused::Path(why) => format!("the path: {why:?}"),
        SessionRefused::Load(_) => "the load".into(),
        SessionRefused::Weights => "the weights".into(),
        SessionRefused::LoadReadsBack => "the load reads back".into(),
        SessionRefused::Schema(why) => format!("the graph: {why:?}"),
        SessionRefused::Values(why) => format!("the auxiliary inputs of requests: {why:?}"),
        SessionRefused::Window { plan, store } => {
            format!("plan {plan} and store {store} differ on whether old pages leave")
        }
        SessionRefused::RequestExceedsPlanRange {
            plan,
            store,
            max_request_tokens: places,
            most,
        } => {
            format!("a request of {places} rows, and plan {plan} speaks of {most} in store {store}")
        }
        SessionRefused::WindowElsewhere { store } => {
            format!("store {store} is not where the graph names it")
        }
        SessionRefused::WindowReads { store, back, reads } => {
            format!("store {store} keeps {back} steps, and the graph reads {reads:?}")
        }
        SessionRefused::WindowUnsaid { store, reads } => {
            format!("store {store} keeps all, and the graph reads its last {reads} steps")
        }
        SessionRefused::WindowsUnlike { first, store } => {
            format!("stores {first} and {store} keep other steps")
        }
        SessionRefused::WindowRoom { store, back, lacks } => {
            format!("store {store} has too few pages for {back} steps: {lacks:?}")
        }
        SessionRefused::StoresNotOpened => "a store of the library".into(),
        SessionRefused::OfferedUnitsMissing => "a store offers units and has none".into(),
        SessionRefused::MixedStores => "stores of both kinds".into(),
        SessionRefused::StoreManagedInFlight { submissions } => {
            format!("{submissions} submissions in flight, and a store has its own units")
        }
        SessionRefused::NoSparePlace { kind, live, places } => {
            format!("{kind} has {places} places for {live} live requests and one more")
        }
        SessionRefused::PlanLacksStore { plan, store } => {
            format!("plan {plan} lacks store {store}")
        }
        SessionRefused::NoRequestSlots => "no request slot".into(),
        SessionRefused::PlanHasSeveralStores { plan, stores } => {
            format!("plan {plan} has {stores} stores")
        }
        SessionRefused::RoundsLeaveSeveral { units } => {
            format!("{units} states a request, and an answer is written in rounds")
        }
        SessionRefused::RoundsNeedRequestSlots => {
            "a store that hands out its own units, and an answer is written in rounds".into()
        }
        SessionRefused::RoundsBesidePass { plan } => {
            format!("plan {plan} only proposes tokens, and an answer is written in rounds")
        }
        SessionRefused::PromptLeavesState { plan } => {
            format!(
                "plan {plan} leaves a state behind a prompt, and an answer is written in rounds"
            )
        }
        SessionRefused::RequestLeaf { plan, leaf, why } => {
            format!("plan {plan}, leaf {leaf} by the request: {why:?}")
        }
        SessionRefused::StoreRoom {
            kind,
            record,
            places,
        } => {
            format!("a store of {kind} for {places} requests, and records of {record}")
        }
        SessionRefused::NoStatePerStep { kind } => {
            format!("a store of {kind} with one state a request")
        }
        SessionRefused::StepInputForm => "the row's form".into(),
        SessionRefused::Filler(why) => format!("the filler: {why:?}"),
        SessionRefused::DepthOnSeveral => "a depth over the root's on several GPUs".into(),
        SessionRefused::FeedOnSeveral => "a word taken on the GPU, on several GPUs".into(),
    }
}
