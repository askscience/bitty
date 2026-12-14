use crate::endpoint::{normalize_endpoint, validate_worker_endpoint_for_dial};
use crate::iroh_transport::{
    self, IrohFrame, BITTY_WORKER_ALPN, DEFAULT_FRAME_LIMIT, WORKER_AWAIT_CHAIN_RESULT,
    WORKER_CLEANUP, WORKER_FORWARD_ACTIVATION, WORKER_FORWARD_CHAIN, WORKER_LOAD_SHARD,
    WORKER_PING,
};
use crate::pb::worker_service_client::WorkerServiceClient;
use crate::pb::{
    ActivationTensor as ProtoActivationTensor, ChainAck, ChainResult, ChainResultRequest,
    ChainStep, LoadShardRequest,
};
use crate::security::BITTY_TOKEN_HEADER;
use crate::ActivationTensor;
use iroh::{Endpoint, EndpointAddr};
use tonic::{Request, Status};

pub async fn connect_worker(
    endpoint: &str,
    iroh_endpoint: Option<Endpoint>,
    cluster_token: Option<String>,
) -> Result<WorkerRpcClient, Status> {
    validate_worker_endpoint_for_dial(endpoint)
        .map_err(|err| Status::invalid_argument(err.to_string()))?;
    if let Some(target) = crate::iroh_transport::parse_iroh_target(endpoint) {
        let iroh_endpoint = iroh_endpoint
            .ok_or_else(|| Status::failed_precondition("this node has no iroh endpoint"))?;
        return Ok(WorkerRpcClient::Iroh(IrohWorkerClient {
            endpoint: iroh_endpoint,
            endpoint_addr: target.endpoint_addr,
            token: target.token.or(cluster_token).unwrap_or_default(),
            connection: None,
            link: String::new(),
        }));
    }
    let client = WorkerServiceClient::connect(normalize_endpoint(endpoint))
        .await
        .map_err(|err| Status::unavailable(err.to_string()))?;
    Ok(WorkerRpcClient::Tcp {
        client,
        token: cluster_token,
    })
}

pub enum WorkerRpcClient {
    Tcp {
        client: WorkerServiceClient<tonic::transport::Channel>,
        token: Option<String>,
    },
    Iroh(IrohWorkerClient),
}

impl WorkerRpcClient {
    pub async fn load_shard(&mut self, request: LoadShardRequest) -> Result<(), Status> {
        match self {
            Self::Tcp { client, token } => {
                client
                    .load_shard(request_with_token(request, token.as_deref()))
                    .await
                    .map_err(|err| Status::failed_precondition(err.to_string()))?;
            }
            Self::Iroh(client) => {
                let _: crate::pb::LoadShardResponse = client
                    .request(WORKER_LOAD_SHARD, &request)
                    .await
                    .map_err(|err| Status::failed_precondition(err.to_string()))?;
            }
        }
        Ok(())
    }

    pub async fn forward_activation(
        &mut self,
        activation: &ActivationTensor,
    ) -> Result<ActivationTensor, Status> {
        match self {
            Self::Tcp { client, token } => ActivationTensor::try_from(
                client
                    .forward_activation(request_with_token(
                        ProtoActivationTensor::from(activation),
                        token.as_deref(),
                    ))
                    .await
                    .map_err(|err| Status::internal(err.to_string()))?
                    .into_inner(),
            )
            .map_err(|err| Status::internal(err.to_string())),
            Self::Iroh(client) => {
                let response = client
                    .request::<_, ProtoActivationTensor>(
                        WORKER_FORWARD_ACTIVATION,
                        &ProtoActivationTensor::from(activation),
                    )
                    .await
                    .map_err(|err| Status::internal(err.to_string()))?;
                ActivationTensor::try_from(response)
                    .map_err(|err| Status::internal(err.to_string()))
            }
        }
    }

    /// Hands a step to the worker. The answer only says that the step arrived: the result
    /// travels on to the next worker.
    pub async fn forward_chain(&mut self, step: ChainStep) -> Result<(), Status> {
        match self {
            Self::Tcp { client, token } => {
                client
                    .forward_chain(request_with_token(step, token.as_deref()))
                    .await?;
            }
            Self::Iroh(client) => {
                let _: ChainAck = client
                    .request(WORKER_FORWARD_CHAIN, &step)
                    .await
                    .map_err(|err| Status::unavailable(err.to_string()))?;
            }
        }
        Ok(())
    }

    /// The round trip of one request that asks for nothing. The first request on a new
    /// connection also pays for the handshake, so it is not the one timed. Only iroh links
    /// are measured: a worker reached over TCP is beside the leader.
    pub async fn ping(&mut self) -> Result<std::time::Duration, Status> {
        let Self::Iroh(client) = self else {
            return Err(Status::unimplemented("a TCP worker is not measured"));
        };
        if client.connection.is_none() {
            let _: crate::pb::PingResponse = client
                .request(WORKER_PING, &crate::pb::PingRequest {})
                .await
                .map_err(|err| Status::unavailable(err.to_string()))?;
        }
        let started = std::time::Instant::now();
        let _: crate::pb::PingResponse = client
            .request(WORKER_PING, &crate::pb::PingRequest {})
            .await
            .map_err(|err| Status::unavailable(err.to_string()))?;
        Ok(started.elapsed())
    }

    /// Waits on the last worker of a route for the token that is going through it.
    pub async fn await_chain_result(
        &mut self,
        request_id: &str,
        token_position: u32,
    ) -> Result<ChainResult, Status> {
        let request = ChainResultRequest {
            request_id: request_id.to_string(),
            token_position,
        };
        match self {
            Self::Tcp { client, token } => Ok(client
                .await_chain_result(request_with_token(request, token.as_deref()))
                .await?
                .into_inner()),
            Self::Iroh(client) => client
                .request(WORKER_AWAIT_CHAIN_RESULT, &request)
                .await
                .map_err(|err| Status::unavailable(err.to_string())),
        }
    }

    pub async fn cleanup(&mut self, request: crate::pb::CleanupRequest) -> Result<(), Status> {
        match self {
            Self::Tcp { client, token } => {
                let _ = client
                    .cleanup(request_with_token(request, token.as_deref()))
                    .await;
            }
            Self::Iroh(client) => {
                let _ = client
                    .request::<_, crate::pb::CleanupResponse>(WORKER_CLEANUP, &request)
                    .await;
            }
        }
        Ok(())
    }
}

pub struct IrohWorkerClient {
    endpoint: Endpoint,
    endpoint_addr: EndpointAddr,
    token: String,
    /// Kept between requests: a token is one request to every worker, and a handshake for
    /// each of them would cost more than the layers.
    connection: Option<iroh::endpoint::Connection>,
    /// How the last request travelled, to say so in the log when it changes.
    link: String,
}

impl IrohWorkerClient {
    async fn request<M, R>(
        &mut self,
        op: u8,
        message: &M,
    ) -> Result<R, iroh_transport::IrohTransportError>
    where
        M: prost::Message,
        R: prost::Message + Default,
    {
        let frame = IrohFrame::message(op, self.token.clone(), message);
        // a connection that died while idle fails here, before anything was sent, so
        // connecting again cannot run a request twice
        let open = match &self.connection {
            Some(connection) => connection.open_bi().await.ok(),
            None => None,
        };
        let (send, recv) = match open {
            Some(streams) => streams,
            None => {
                let connection = self
                    .endpoint
                    .connect(self.endpoint_addr.clone(), BITTY_WORKER_ALPN)
                    .await?;
                let streams = connection.open_bi().await?;
                self.connection = Some(connection);
                streams
            }
        };
        let response =
            iroh_transport::request_on_stream(send, recv, frame, DEFAULT_FRAME_LIMIT).await?;
        self.note_link();
        response.decode_message(op)
    }
}

impl WorkerRpcClient {
    /// The round trip of the path the connection to the worker uses now, when it is known:
    /// straight or through a relay, what the tokens of a request will cross.
    pub fn link_rtt_ms(&self) -> Option<f64> {
        match self {
            Self::Tcp { .. } => None,
            Self::Iroh(client) => client.connection.as_ref().and_then(|connection| {
                connection
                    .paths()
                    .into_iter()
                    .find(|path| path.is_selected())
                    .and_then(|path| path.rtt())
                    .map(|rtt| rtt.as_secs_f64() * 1000.0)
            }),
        }
    }
}

impl WorkerRpcClient {
    /// The link to the worker in a few words, "direct 4 ms" or "relay 146 ms", for the log
    /// of the leader. Empty when it is not known.
    pub fn link_summary(&self) -> String {
        let Self::Iroh(client) = self else {
            return String::new();
        };
        let Some(path) = client.connection.as_ref().and_then(|connection| {
            connection
                .paths()
                .into_iter()
                .find(|path| path.is_selected())
        }) else {
            return String::new();
        };
        let kind = if path.is_relay() { "relay" } else { "direct" };
        match path.rtt() {
            Some(rtt) => format!("{kind} {} ms", rtt.as_millis()),
            None => kind.to_string(),
        }
    }
}

impl IrohWorkerClient {
    /// Says in the log whether the worker is reached straight or through a relay, each time
    /// that changes. Through a relay every token crosses a server far away, which can cost
    /// more than the layers.
    fn note_link(&mut self) {
        let Some(path) = self.connection.as_ref().and_then(|connection| {
            connection
                .paths()
                .into_iter()
                .find(|path| path.is_selected())
        }) else {
            return;
        };
        let link = link_text(path.is_relay(), &format!("{:?}", path.remote_addr()));
        if link != self.link {
            let rtt = path
                .rtt()
                .map(|rtt| format!(", round trip {} ms", rtt.as_millis()))
                .unwrap_or_default();
            eprintln!(
                "bitty: link to {}: {link}{rtt}",
                self.endpoint_addr.id.fmt_short()
            );
            self.link = link;
        }
    }
}

fn link_text(relay: bool, addr: &str) -> String {
    if relay {
        format!("through a relay ({addr})")
    } else {
        format!("direct ({addr})")
    }
}

fn request_with_token<T>(message: T, token: Option<&str>) -> Request<T> {
    let mut request = Request::new(message);
    if let Some(token) = token.filter(|token| !token.is_empty()) {
        if let Ok(value) = token.parse() {
            request.metadata_mut().insert(BITTY_TOKEN_HEADER, value);
        }
    }
    request
}

/// What went wrong, for a log or an error passed on. Some failures, like a worker of an
/// older version that does not know a call, come with a code and no words.
pub fn status_text(status: &Status) -> String {
    if status.message().is_empty() {
        status.code().description().to_string()
    } else {
        status.message().to_string()
    }
}
