//! Language-model layer for aks_whisper: an OpenAI-compatible chat client and the manager
//! for the bundled `llama-server` sidecar.
//!
//! Nothing here links llama.cpp (it would clash with whisper-rs's ggml); local models are
//! served by a separate `llama-server` process ([`Sidecar`]) and reached through
//! [`OpenAiLlmClient`]. [`RewriteEngine`] builds the rewrite prompt ([`prompt`]), sends it
//! and checks the reply ([`guard`]).

pub mod client;
pub mod engine;
pub mod guard;
#[cfg(windows)]
mod job_windows;
pub mod locate;
pub mod prompt;
pub mod sidecar;

#[cfg(test)]
mod test_server;

pub use client::{
    ChatMessage, ChatRequest, ChatResponse, LlmEndpoint, LlmError, OpenAiLlmClient, Role, Usage,
};
pub use engine::{LlmBackend, RewriteEngine};
pub use locate::{find_llama_server, server_file_name};
pub use sidecar::{
    Lease, Sidecar, SidecarConfig, SidecarEndpoint, SidecarError, SidecarStatus, kill_stale,
};
