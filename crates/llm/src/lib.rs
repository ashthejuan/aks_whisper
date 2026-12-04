//! Language-model layer for aks_whisper: an OpenAI-compatible chat client.
//!
//! Nothing here links llama.cpp (it would clash with whisper-rs's ggml); local models are
//! served by a separate `llama-server` process and reached through [`OpenAiLlmClient`].

pub mod client;

#[cfg(test)]
mod test_server;

pub use client::{
    ChatMessage, ChatRequest, ChatResponse, LlmEndpoint, LlmError, OpenAiLlmClient, Role, Usage,
};
