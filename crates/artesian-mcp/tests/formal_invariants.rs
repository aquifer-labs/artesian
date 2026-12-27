// SPDX-License-Identifier: Apache-2.0

//! Formal protocol & security invariant tests for `artesian-mcp`:
//! - I-7.1: `is_pre_init_notification` matches ONLY typed `Notification` variant.
//! - I-7.2: `DiscoveryFallback` pre-init state machine (`server/discover` -> `-32601`,
//!   stays `awaiting_initialize = true` until `InitializeRequest`).
//! - I-7.3: `skill_replay` execution is opt-in and disabled by default.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

use artesian_mcp::{DiscoveryFallback, MemoryServer, is_pre_init_notification};
use proptest::prelude::*;
use rmcp::{
    RoleServer,
    model::{ClientJsonRpcMessage, ErrorCode, JsonRpcMessage, NumberOrString},
    service::{RxJsonRpcMessage, ServerInitializeError, TxJsonRpcMessage},
    transport::Transport,
};
use serde_json::json;

#[derive(Default)]
struct StubTransport {
    incoming: VecDeque<RxJsonRpcMessage<RoleServer>>,
    outgoing: Arc<Mutex<Vec<TxJsonRpcMessage<RoleServer>>>>,
}

impl Transport<RoleServer> for StubTransport {
    type Error = std::io::Error;

    fn send(
        &mut self,
        item: TxJsonRpcMessage<RoleServer>,
    ) -> impl Future<Output = Result<(), Self::Error>> + Send + 'static {
        self.outgoing.lock().unwrap().push(item);
        std::future::ready(Ok(()))
    }

    async fn receive(&mut self) -> Option<RxJsonRpcMessage<RoleServer>> {
        self.incoming.pop_front()
    }

    async fn close(&mut self) -> Result<(), Self::Error> {
        Ok(())
    }
}

fn discover_msg(id: i64) -> RxJsonRpcMessage<RoleServer> {
    serde_json::from_value(json!({
        "jsonrpc": "2.0",
        "id": id,
        "method": "server/discover"
    }))
    .expect("valid server/discover message")
}

fn init_msg(id: i64) -> RxJsonRpcMessage<RoleServer> {
    serde_json::from_value(json!({
        "jsonrpc": "2.0",
        "id": id,
        "method": "initialize",
        "params": {
            "protocolVersion": "2025-03-26",
            "capabilities": {},
            "clientInfo": { "name": "formal-test", "version": "0.1.0" }
        }
    }))
    .expect("valid initialize message")
}

fn custom_msg(id: i64, method: &str) -> RxJsonRpcMessage<RoleServer> {
    serde_json::from_value(json!({
        "jsonrpc": "2.0",
        "id": id,
        "method": method
    }))
    .expect("valid custom request message")
}

#[test]
fn pre_init_notification_matches_only_typed_notification_variant() {
    let spoofed_msg: ClientJsonRpcMessage = serde_json::from_value(json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "ping",
        "params": { "note": "Notification(spoofed)" }
    }))
    .expect("valid spoofed request");
    let spoofed_request = anyhow::Error::new(ServerInitializeError::ExpectedInitializeRequest(
        Some(spoofed_msg),
    ));
    assert!(!is_pre_init_notification(&spoofed_request));

    let notification_msg: ClientJsonRpcMessage = serde_json::from_value(json!({
        "jsonrpc": "2.0",
        "method": "notifications/cancelled",
        "params": { "requestId": 1, "reason": "probe" }
    }))
    .expect("valid cancelled notification");
    let notification = anyhow::Error::new(ServerInitializeError::ExpectedInitializeRequest(Some(
        notification_msg,
    )));
    assert!(is_pre_init_notification(&notification));

    let empty = anyhow::Error::new(ServerInitializeError::ExpectedInitializeRequest(None));
    assert!(!is_pre_init_notification(&empty));
}

#[test]
fn skill_execution_is_opt_in_and_disabled_by_default() {
    let dir = artesian_test_support::TempDir::new("formal-skill-opt-in");
    let default_server = MemoryServer::new(dir.path());
    assert!(!default_server.skill_execution_enabled());

    let routed = MemoryServer::new(dir.path()).with_router_enabled(true);
    assert!(!routed.skill_execution_enabled());
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(128))]

    #[test]
    fn proptest_discovery_fallback_state_machine(
        probe_ids in proptest::collection::vec(1i64..1000i64, 0..8),
        init_id in 1001i64..2000i64,
        post_init_id in 2001i64..3000i64,
    ) {
        let rt = tokio::runtime::Builder::new_current_thread()
            .build()
            .expect("tokio runtime");
        rt.block_on(async move {
            let mut incoming = VecDeque::new();
            for &id in &probe_ids {
                incoming.push_back(discover_msg(id));
            }
            incoming.push_back(init_msg(init_id));
            incoming.push_back(discover_msg(post_init_id));
            incoming.push_back(custom_msg(post_init_id + 1, "ping"));

            let outgoing = Arc::new(Mutex::new(Vec::new()));
            let mut transport = DiscoveryFallback::new(StubTransport {
                incoming,
                outgoing: Arc::clone(&outgoing),
            });
            assert!(transport.is_awaiting_initialize());

            // First message surfaced must be InitializeRequest; all prior probes handled inline.
            let first = transport.receive().await.expect("initialize message");
            assert!(!transport.is_awaiting_initialize());
            match first {
                JsonRpcMessage::Request(req) => assert_eq!(req.id, NumberOrString::Number(init_id)),
                other => panic!("expected InitializeRequest, got {other:?}"),
            }

            // Post-init server/discover passes through unmodified (no extra inline error).
            let second = transport.receive().await.expect("post-init discover");
            match second {
                JsonRpcMessage::Request(req) => {
                    assert_eq!(req.id, NumberOrString::Number(post_init_id));
                }
                other => panic!("expected post-init request, got {other:?}"),
            }

            // Drain remaining message.
            let third = transport.receive().await.expect("post-init ping");
            match third {
                JsonRpcMessage::Request(req) => {
                    assert_eq!(req.id, NumberOrString::Number(post_init_id + 1));
                }
                other => panic!("expected ping request, got {other:?}"),
            }
            assert!(transport.receive().await.is_none());

            // Verify exact -32601 replies for every pre-init probe in order.
            let sent = outgoing.lock().unwrap();
            assert_eq!(sent.len(), probe_ids.len());
            for (msg, expected_id) in sent.iter().zip(probe_ids.iter()) {
                match msg {
                    JsonRpcMessage::Error(err) => {
                        assert_eq!(err.id, Some(NumberOrString::Number(*expected_id)));
                        assert_eq!(err.error.code, ErrorCode::METHOD_NOT_FOUND);
                    }
                    other => panic!("expected JSON-RPC error reply, got {other:?}"),
                }
            }
        });
    }
}
