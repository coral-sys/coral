//! What the sessions of this crate's tests share: the checkpoint that is the table alone, and a
//! refusal in words.
#![allow(dead_code, reason = "each test file uses a part of it")]
use coral_runtime_session::execution_state::calls::SessionRefused;
use coral_plan_ir::data::DeploymentData;
use coral_runtime_plugin::plugin::checkpoint::file::CheckpointFile;
use coral_runtime_plugin::plugin::checkpoint::{CheckpointFormat, FormatError, TensorEntry};
use coral_runtime_plugin::plugin::tensor::TensorData;
use coral_runtime_plugin::plugin::NamedTensor;
use coral_runtime_plugin::plugin::checkpoint::pieces::file_digest;

/// A checkpoint file that is the table and nothing else: four `u32` words, no header.
pub struct TableFile;

impl CheckpointFormat for TableFile {
    fn prefix_len() -> usize {
        0
    }

    fn header_len(_prefix: &[u8]) -> Option<u64> {
        Some(0)
    }

    fn open(_header: &[u8], file_len: u64) -> Result<Vec<TensorEntry>, FormatError> {
        if file_len != 16 {
            return Err(FormatError::Header);
        }
        let (name, dtype) = (b"table".to_vec(), b"U32".to_vec());
        Ok(vec![TensorEntry {
            name,
            dtype,
            shape: vec![2, 2],
            elem_bytes: 4,
            lo: 0,
            hi: file_len,
        }])
    }
}

/// The first word of `b`.
pub fn word(b: &[u8]) -> u32 {
    u32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

/// The digests of the two launches, as the deployment names them. No code has them.
pub fn digests(d: &DeploymentData) -> [[u8; 32]; 2] {
    [4, 5].map(|c: usize| {
        d.contracts[c].events[0].launches[0]
            .digest
            .as_slice()
            .try_into()
            .expect("32 bytes")
    })
}

/// The tensor `name` of these words.
pub fn u32s(name: &str, words: &[u32]) -> NamedTensor {
    NamedTensor {
        name: name.into(),
        data: TensorData::of_u32s(words),
    }
}

/// Why no session was opened, in words.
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

/// A checkpoint file with the table 0, 1, 1, 0, and its digest.
pub fn checkpoint() -> (CheckpointFile<TableFile>, [u8; 32]) {
    let data: Vec<u8> = [0u32, 1, 1, 0]
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect();
    let pin = file_digest(&data);
    let Ok(file) = CheckpointFile::<TableFile>::check(vec![], data, &pin) else {
        panic!("the file does not read")
    };
    (file, pin)
}
