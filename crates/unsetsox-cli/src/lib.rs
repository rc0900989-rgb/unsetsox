#![forbid(unsafe_code)]
#![deny(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::todo,
    clippy::unimplemented,
    clippy::unreachable
)]

//! Shared CLI helpers for `unsetsox` and `unsetsoxi`.

pub mod parser;
pub mod soxi;
