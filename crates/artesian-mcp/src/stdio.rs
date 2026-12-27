// SPDX-License-Identifier: Apache-2.0

use rmcp::{
    RoleServer, ServiceExt,
    model::{ClientRequest, ErrorCode, ErrorData, JsonRpcMessage},
    service::{RxJsonRpcMessage, TxJsonRpcMessage},
    transport::{Transport, async_rw::AsyncRwTransport},
};

use crate::MemoryServer;

pub(crate) async fn serve_stdio(server: MemoryServer) -> anyhow::Result<()> {
    let (input, output) = rmcp::transport::stdio();
    let transport = DiscoveryFallback {
        inner: AsyncRwTransport::new_server(input, output),
        awaiting_initialize: true,
    };
    server.serve(transport).await?.waiting().await?;
    Ok(())
}

/// Let discovery-first clients fall back to the existing stateful MCP handshake on this pipe.
#[doc(hidden)]
pub struct DiscoveryFallback<T> {
    inner: T,
    awaiting_initialize: bool,
}

impl<T> DiscoveryFallback<T> {
    #[doc(hidden)]
    pub fn new(inner: T) -> Self {
        Self {
            inner,
            awaiting_initialize: true,
        }
    }

    #[doc(hidden)]
    pub fn is_awaiting_initialize(&self) -> bool {
        self.awaiting_initialize
    }
}

impl<T: Transport<RoleServer>> Transport<RoleServer> for DiscoveryFallback<T> {
    type Error = T::Error;

    fn send(
        &mut self,
        item: TxJsonRpcMessage<RoleServer>,
    ) -> impl Future<Output = Result<(), Self::Error>> + Send + 'static {
        self.inner.send(item)
    }

    async fn receive(&mut self) -> Option<RxJsonRpcMessage<RoleServer>> {
        while self.awaiting_initialize {
            let message = self.inner.receive().await?;
            if let JsonRpcMessage::Request(request) = &message {
                match &request.request {
                    ClientRequest::InitializeRequest(_) => self.awaiting_initialize = false,
                    ClientRequest::CustomRequest(method) if method.method == "server/discover" => {
                        self.inner
                            .send(JsonRpcMessage::error(
                                ErrorData::new(
                                    ErrorCode::METHOD_NOT_FOUND,
                                    "Method not found",
                                    None,
                                ),
                                Some(request.id.clone()),
                            ))
                            .await
                            .ok()?;
                        continue;
                    }
                    _ => {}
                }
            }
            return Some(message);
        }
        self.inner.receive().await
    }

    async fn close(&mut self) -> Result<(), Self::Error> {
        self.inner.close().await
    }
}
