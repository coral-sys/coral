//! Starts of DeepSeek-V2-Lite on a host without a GPU, up to its real plans, and what is refused.
use super::*;
use coral_h100_starts::{finds_eight, FLAG};

mod deepseek;

/// The published settings of Llama 3.1, which no server here takes.
const LLAMA: &[u8] = include_bytes!("../../../../std/models/configs/llama31_8b.config.json");
