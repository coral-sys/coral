// Upstream: https://github.com/openxla/xla @ 7569bb963f908ae63e616c4f6b3ff959b4b8190f
// xla/pjrt/c/pjrt_c_api.h (Apache-2.0)
//
// Changes: Coral's own code, with the numbers and names of the header's buffer types.
//! **Bindings of the PJRT C API**, the C interface by which a device's plugin takes compiled
//! programs. The plugin is opened at run time; nothing links it.
//!
//! - [`api`]: the plugin's table of functions, and how one of them is called;
//! - [`client`]: open the plugin and its client, list the devices, load or compile a program,
//!   close;
//! - [`exec`]: buffers, executions, events, read-backs;
//! - [`library`]: what each call promises, for code that is proved over it;
//! - [`folder`]: a folder of the programs that were compiled.
//!
//! One function makes one call of the plugin, with the calls that its error object needs. What a
//! caller may do in which order is not checked here. The promises in [`library`] say it as
//! conditions.
//!
//! **An object of the plugin that is dropped is not destroyed.** Each has a call that destroys it,
//! so an early return never frees memory that a device may still write.
use std::fmt;

pub mod api;
pub mod client;
pub mod exec;
pub mod folder;
pub mod layouts;
pub mod library;
#[cfg(test)]
mod smoke;
#[cfg(test)]
mod without_chips;

/// An error of the plugin, or a refusal of this crate before it called the plugin.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PjrtError {
    /// `PJRT_Error_Code`, or 0 for a refusal of this crate.
    pub code: i32,
    /// The plugin's message, or this crate's.
    pub message: String,
}

impl PjrtError {
    /// A refusal of this crate, before any call of the plugin.
    pub fn refused(message: impl Into<String>) -> Self {
        PjrtError {
            code: 0,
            message: message.into(),
        }
    }
}

impl fmt::Display for PjrtError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} (PJRT code {})", self.message, self.code)
    }
}

impl std::error::Error for PjrtError {}

/// A `PJRT_Buffer_Type`: an element's format, with its number in the C interface.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum BufferType {
    /// `PJRT_Buffer_Type_PRED`.
    Pred = 1,
    /// `PJRT_Buffer_Type_S8`.
    S8 = 2,
    /// `PJRT_Buffer_Type_S32`.
    S32 = 4,
    /// `PJRT_Buffer_Type_S64`.
    S64 = 5,
    /// `PJRT_Buffer_Type_U8`.
    U8 = 6,
    /// `PJRT_Buffer_Type_U16`.
    U16 = 7,
    /// `PJRT_Buffer_Type_U32`.
    U32 = 8,
    /// `PJRT_Buffer_Type_F16`.
    F16 = 10,
    /// `PJRT_Buffer_Type_F32`.
    F32 = 11,
    /// `PJRT_Buffer_Type_BF16`.
    Bf16 = 13,
    /// `PJRT_Buffer_Type_F8E4M3FN`.
    F8E4M3Fn = 17,
}

impl BufferType {
    /// The format of a number of the C interface. `None`: a format that this crate has no name for.
    pub fn from_code(code: i32) -> Option<BufferType> {
        const KNOWN: [BufferType; 11] = [
            BufferType::Pred,
            BufferType::S8,
            BufferType::S32,
            BufferType::S64,
            BufferType::U8,
            BufferType::U16,
            BufferType::U32,
            BufferType::F16,
            BufferType::F32,
            BufferType::Bf16,
            BufferType::F8E4M3Fn,
        ];
        KNOWN.into_iter().find(|known| *known as i32 == code)
    }
}
