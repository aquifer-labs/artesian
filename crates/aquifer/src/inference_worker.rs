// SPDX-License-Identifier: Apache-2.0

//! A per-user Unix inference process. Storage, tenancy and MCP sessions stay in their callers.

mod pressure;

use std::{
    borrow::Cow,
    env, fs,
    fs::{File, OpenOptions},
    io::{self, ErrorKind, Read, Write},
    os::{
        fd::AsFd,
        unix::{
            fs::{DirBuilderExt, FileTypeExt, MetadataExt, OpenOptionsExt, PermissionsExt},
            net::{UnixListener, UnixStream},
            process::CommandExt,
        },
    },
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::{
        Mutex, OnceLock,
        mpsc::{self, RecvTimeoutError, SyncSender},
    },
    thread,
    time::{Duration, Instant},
};

use nix::{
    errno::Errno,
    fcntl::{Flock, FlockArg},
    poll::{PollFd, PollFlags, PollTimeout, poll},
    unistd::Uid,
};
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use socket2::{Domain, SockAddr, Socket, Type};

use crate::{
    FastembedReranker, FastembedTextEmbedder, MemoryError, MemoryResult,
    PINNED_FASTEMBED_DIMENSIONS, Reranker, SearchHit, TextEmbedder, types::InferenceWorkerDeadline,
};

/// Internal executable entry point used by both the multicall binary and standalone MCP.
pub const INFERENCE_WORKER_ARG: &str = "--inference-worker";
const SOCKET: &str = "v1.sock";
const MAX_FRAME: usize = 8 * 1024 * 1024;
const MAX_DOCUMENTS: usize = 4096;
const STARTUP: Duration = Duration::from_secs(10);
const REQUEST_IO: Duration = Duration::from_secs(10);
const KEEPALIVE_IDLE: Duration = Duration::from_millis(50);
const KEEPALIVE_BURST_MAX: Duration = Duration::from_millis(250);
const MAX_REQUESTS_PER_CONN: usize = 16;
const TOKEN_COUNT_TIMEOUT: Duration = Duration::from_secs(2);
const INFERENCE: Duration = Duration::from_secs(180);
const COLD_MODEL: Duration = Duration::from_secs(30 * 60);
const IDLE: Duration = Duration::from_secs(300);
const MAX_RERANK_PASSAGE_CHARS: usize = 1_500;
const DEFAULT_RERANK_TIMEOUT_MS: u64 = 5_000;
const MIN_RERANK_TIMEOUT_MS: u64 = 500;
const MAX_RERANK_TIMEOUT_MS: u64 = 180_000;

/// Truncate a passage sent to the cross-encoder reranker on a UTF-8 char boundary.
/// BGE cross-encoders cap sequence length at 512 tokens; ~1,500 chars keeps typical
/// passages near ~350-450 tokens without losing leading signal.
fn truncate_rerank_passage(text: &str) -> &str {
    match text.char_indices().nth(MAX_RERANK_PASSAGE_CHARS) {
        Some((byte_idx, _)) => &text[..byte_idx],
        None => text,
    }
}

fn parse_rerank_timeout_ms(raw: Option<&str>) -> Duration {
    let ms = raw
        .and_then(|value| value.trim().parse::<u64>().ok())
        .unwrap_or(DEFAULT_RERANK_TIMEOUT_MS)
        .clamp(MIN_RERANK_TIMEOUT_MS, MAX_RERANK_TIMEOUT_MS);
    Duration::from_millis(ms)
}

fn rerank_timeout() -> Duration {
    let raw = env::var("ARTESIAN_RERANK_TIMEOUT_MS").ok();
    parse_rerank_timeout_ms(raw.as_deref())
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
enum Request<'a> {
    Query(Cow<'a, str>),
    Passage(Cow<'a, str>),
    Passages(Vec<Cow<'a, str>>),
    TokenCounts(Vec<Cow<'a, str>>),
    Rank {
        query: Cow<'a, str>,
        documents: Vec<Cow<'a, str>>,
        limit: usize,
    },
}

#[derive(Serialize, Deserialize)]
enum Response {
    Vector(Vec<f32>),
    Vectors(Vec<Vec<f32>>),
    Ranked(Vec<(usize, f32)>),
    TokenCounts(Vec<usize>),
    Error(String),
}

/// Lazily connects to the worker. Constructing a client does not start a child or load any model.
#[derive(Clone, Copy, Debug, Default)]
pub struct SharedInferenceClient;

fn cached_stream_slot() -> &'static Mutex<Option<(PathBuf, UnixStream)>> {
    static SLOT: OnceLock<Mutex<Option<(PathBuf, UnixStream)>>> = OnceLock::new();
    SLOT.get_or_init(|| Mutex::new(None))
}

impl SharedInferenceClient {
    fn request(request: &Request<'_>) -> MemoryResult<Response> {
        Self::request_with_timeout(request, INFERENCE)
    }

    fn request_with_timeout(
        request: &Request<'_>,
        read_timeout: Duration,
    ) -> MemoryResult<Response> {
        let dir = runtime_dir()?;
        let take_cached = || {
            let mut guard = cached_stream_slot()
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if guard
                .as_ref()
                .is_some_and(|(cached_dir, _)| cached_dir == &dir)
            {
                guard.take().map(|(_, stream)| stream)
            } else {
                None
            }
        };
        let put_cached = |stream: UnixStream| {
            let mut guard = cached_stream_slot()
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            *guard = Some((dir.clone(), stream));
        };
        let exchange = |mut stream: UnixStream| -> io::Result<(UnixStream, Response)> {
            write_frame(&mut stream, request, REQUEST_IO)?;
            let reply = read_frame::<Response>(&mut stream, read_timeout)?;
            Ok((stream, reply))
        };
        let mut response = None;
        if let Some(cached) = take_cached() {
            match exchange(cached) {
                Ok((stream, reply)) => {
                    put_cached(stream);
                    response = Some(reply);
                }
                Err(error)
                    if matches!(
                        error.kind(),
                        ErrorKind::UnexpectedEof
                            | ErrorKind::BrokenPipe
                            | ErrorKind::ConnectionReset
                            | ErrorKind::TimedOut
                            | ErrorKind::WouldBlock
                    ) => {}
                Err(error) => return Err(error.into()),
            }
        }
        let response = match response {
            Some(reply) => reply,
            None => {
                let fresh = || {
                    let stream = connect_or_start(&dir, STARTUP, || spawn_worker(&dir))?;
                    exchange(stream)
                };
                // Re-running inference is idempotent if an idle exit or crash races this request.
                let (stream, reply) = match fresh() {
                    Err(error)
                        if matches!(
                            error.kind(),
                            ErrorKind::UnexpectedEof
                                | ErrorKind::BrokenPipe
                                | ErrorKind::ConnectionReset
                        ) =>
                    {
                        fresh()?
                    }
                    result => result?,
                };
                put_cached(stream);
                reply
            }
        };
        match response {
            Response::Error(message) => Err(MemoryError::BackendUnavailable(message)),
            reply => Ok(reply),
        }
    }

    /// Use the same exact token counter as the host, without loading its BPE table in each MCP.
    pub fn token_counts(texts: &[&str]) -> MemoryResult<Vec<usize>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        if texts.len() > MAX_DOCUMENTS {
            return Err(invalid("too many token-count inputs").into());
        }
        let documents = texts.iter().map(|text| Cow::Borrowed(*text)).collect();
        match Self::request_with_timeout(&Request::TokenCounts(documents), TOKEN_COUNT_TIMEOUT)? {
            Response::TokenCounts(counts)
                if counts.len() == texts.len()
                    && counts
                        .iter()
                        .zip(texts)
                        .all(|(count, text)| *count <= text.len()) =>
            {
                Ok(counts)
            }
            _ => Err(invalid("invalid token-count response").into()),
        }
    }

    fn embed(request: &Request<'_>) -> MemoryResult<Vec<f32>> {
        match Self::request(request)? {
            Response::Vector(v)
                if v.len() == PINNED_FASTEMBED_DIMENSIONS && v.iter().all(|x| x.is_finite()) =>
            {
                Ok(v)
            }
            _ => Err(invalid("invalid inference vector").into()),
        }
    }
}

impl TextEmbedder for SharedInferenceClient {
    fn embed_query(&self, text: &str) -> MemoryResult<Vec<f32>> {
        Self::embed(&Request::Query(text.into()))
    }

    fn embed_passage(&self, text: &str) -> MemoryResult<Vec<f32>> {
        Self::embed(&Request::Passage(text.into()))
    }

    fn embed_passages(&self, texts: &[&str]) -> MemoryResult<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        if texts.len() == 1 {
            return Ok(vec![self.embed_passage(texts[0])?]);
        }
        if texts.len() > MAX_DOCUMENTS {
            return Err(invalid("too many passage inputs").into());
        }
        let documents = texts.iter().map(|text| Cow::Borrowed(*text)).collect();
        match Self::request(&Request::Passages(documents))? {
            Response::Vectors(vectors)
                if vectors.len() == texts.len()
                    && vectors.iter().all(|v| {
                        v.len() == PINNED_FASTEMBED_DIMENSIONS && v.iter().all(|x| x.is_finite())
                    }) =>
            {
                Ok(vectors)
            }
            _ => Err(invalid("invalid inference vector batch").into()),
        }
    }
}

impl Reranker for SharedInferenceClient {
    fn rerank(
        &self,
        query: &str,
        hits: Vec<SearchHit>,
        limit: usize,
    ) -> MemoryResult<Vec<SearchHit>> {
        if hits.len() <= limit {
            return Ok(hits);
        }
        if hits.len() > MAX_DOCUMENTS {
            return Err(invalid("too many rerank documents").into());
        }
        let documents = hits
            .iter()
            .map(|hit| Cow::Borrowed(truncate_rerank_passage(hit.record.content.as_str())))
            .collect();
        let reply = Self::request_with_timeout(
            &Request::Rank {
                query: query.into(),
                documents,
                limit,
            },
            rerank_timeout(),
        )?;
        let Response::Ranked(ranked) = reply else {
            return Err(invalid("invalid rerank response").into());
        };
        if ranked.len() != limit {
            return Err(invalid("incomplete rerank response").into());
        }
        let mut hits: Vec<_> = hits.into_iter().map(Some).collect();
        ranked
            .into_iter()
            .map(|(index, score)| {
                let mut hit = hits
                    .get_mut(index)
                    .and_then(Option::take)
                    .filter(|_| score.is_finite())
                    .ok_or_else(|| invalid("invalid rerank result"))?;
                hit.score = score;
                Ok(hit)
            })
            .collect()
    }
}

fn invalid(message: &'static str) -> io::Error {
    io::Error::new(ErrorKind::InvalidData, message)
}

fn runtime_dir() -> io::Result<PathBuf> {
    if let Some(path) = env::var_os("ARTESIAN_INFERENCE_RUNTIME_DIR") {
        let path = PathBuf::from(path);
        if !path.is_absolute() {
            return Err(invalid("ARTESIAN_INFERENCE_RUNTIME_DIR must be absolute"));
        }
        check_private_dir(&path)?;
        SockAddr::unix(path.join(SOCKET))?;
        return Ok(path);
    }
    let dir = Path::new("/tmp").join(format!("artesian-inference-{}", Uid::effective()));
    private_dir(&dir)?;
    Ok(dir)
}

fn private_dir(dir: &Path) -> io::Result<()> {
    match fs::DirBuilder::new().mode(0o700).create(dir) {
        Ok(()) => {}
        Err(e) if e.kind() == ErrorKind::AlreadyExists => {}
        Err(e) => return Err(e),
    }
    check_private_dir(dir)
}

fn check_private_dir(dir: &Path) -> io::Result<()> {
    let metadata = fs::symlink_metadata(dir)?;
    if !metadata.is_dir()
        || metadata.uid() != Uid::effective().as_raw()
        || metadata.mode() & 0o077 != 0
    {
        return Err(io::Error::new(
            ErrorKind::PermissionDenied,
            "inference directory must be owned by this user with mode 0700",
        ));
    }
    Ok(())
}

#[cfg(any(target_os = "linux", target_os = "android"))]
fn peer_uid(stream: &UnixStream) -> io::Result<u32> {
    Ok(nix::sys::socket::getsockopt(stream, nix::sys::socket::sockopt::PeerCredentials)?.uid())
}

#[cfg(any(
    target_vendor = "apple",
    target_os = "freebsd",
    target_os = "netbsd",
    target_os = "openbsd",
    target_os = "dragonfly"
))]
fn peer_uid(stream: &UnixStream) -> io::Result<u32> {
    Ok(nix::unistd::getpeereid(stream)?.0.as_raw())
}

#[cfg(not(any(
    target_os = "linux",
    target_os = "android",
    target_vendor = "apple",
    target_os = "freebsd",
    target_os = "netbsd",
    target_os = "openbsd",
    target_os = "dragonfly"
)))]
fn peer_uid(_: &UnixStream) -> io::Result<u32> {
    Err(io::Error::new(
        ErrorKind::Unsupported,
        "peer credentials unavailable on this target",
    ))
}

fn authenticate(stream: &UnixStream) -> io::Result<()> {
    if peer_uid(stream)? != Uid::effective().as_raw() {
        return Err(io::Error::new(
            ErrorKind::PermissionDenied,
            "inference socket peer belongs to another user",
        ));
    }
    Ok(())
}

fn try_lock(path: &Path) -> io::Result<Option<Flock<File>>> {
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .mode(0o600)
        .custom_flags(nix::libc::O_NOFOLLOW)
        .open(path)?;
    match Flock::lock(file, FlockArg::LockExclusiveNonblock) {
        Ok(lock) => Ok(Some(lock)),
        Err((_, Errno::EAGAIN)) => Ok(None),
        Err((_, error)) => Err(error.into()),
    }
}

fn connect(path: &Path, timeout: Duration) -> io::Result<UnixStream> {
    let socket = Socket::new(Domain::UNIX, Type::STREAM, None)?;
    socket.connect_timeout(&SockAddr::unix(path)?, timeout)?;
    let stream = UnixStream::from(socket);
    authenticate(&stream)?;
    Ok(stream)
}

fn connect_or_start(
    dir: &Path,
    timeout: Duration,
    spawn: impl Fn() -> io::Result<()>,
) -> io::Result<UnixStream> {
    let socket_path = dir.join(SOCKET);
    let owner_path = dir.join("owner.lock");
    let deadline = Instant::now() + timeout;
    let mut launch_lock = None;
    let mut launched = false;
    loop {
        match connect(&socket_path, remaining(deadline)?) {
            Ok(stream) => return Ok(stream),
            Err(error)
                if matches!(
                    error.kind(),
                    ErrorKind::NotFound | ErrorKind::ConnectionRefused
                ) =>
            {
                if !launched {
                    if launch_lock.is_none() {
                        launch_lock = try_lock(&dir.join("start.lock"))?;
                    }
                    // A worker owns this lock from before bind until after unlink.
                    // Keep the launch election while it retires. Release the owner
                    // probe before spawning so the new worker can take ownership.
                    let can_start = launch_lock.is_some() && try_lock(&owner_path)?.is_some();
                    if can_start {
                        spawn()?;
                        launched = true;
                    }
                }
            }
            Err(error) if error.kind() == ErrorKind::WouldBlock => {}
            Err(error) => return Err(error),
        }
        thread::sleep(Duration::from_millis(25).min(remaining(deadline)?));
    }
}

fn explicit_cache() -> io::Result<Option<(&'static str, PathBuf)>> {
    for name in ["HF_HOME", "FASTEMBED_CACHE_DIR"] {
        if let Some(path) = env::var_os(name).map(PathBuf::from) {
            if !path.is_absolute() {
                return Err(invalid(
                    "inference model cache override must be an absolute path",
                ));
            }
            return Ok(Some((name, path)));
        }
    }
    Ok(None)
}

fn spawn_worker(dir: &Path) -> io::Result<()> {
    let mut cmd = Command::new(env::current_exe()?);
    cmd.arg(INFERENCE_WORKER_ARG)
        .env_clear()
        .current_dir(dir)
        .process_group(0)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    for name in [
        "HOME",
        "ARTESIAN_INFERENCE_RUNTIME_DIR",
        "ARTESIAN_EMBEDDER_IDLE_SECS",
        "HF_ENDPOINT",
        "HF_TOKEN",
        "HF_HUB_OFFLINE",
        "HTTPS_PROXY",
        "HTTP_PROXY",
        "ALL_PROXY",
        "NO_PROXY",
        "https_proxy",
        "http_proxy",
        "all_proxy",
        "no_proxy",
        "SSL_CERT_FILE",
        "SSL_CERT_DIR",
        "ORT_DYLIB_PATH",
    ] {
        if let Some(value) = env::var_os(name) {
            cmd.env(name, value);
        }
    }
    let cache = explicit_cache()?;
    if let Some((name, path)) = cache {
        cmd.env(name, path);
    } else {
        let home = env::var_os("HOME")
            .map(PathBuf::from)
            .filter(|p| p.is_absolute())
            .ok_or_else(|| invalid("inference worker requires HOME or an absolute model cache"))?;
        let base = home.join(".cache/artesian");
        fs::DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(&base)?;
        let cache_dir = base.join("fastembed");
        private_dir(&cache_dir)?;
        cmd.env("FASTEMBED_CACHE_DIR", cache_dir);
    }
    let mut child: Child = cmd.spawn()?;
    // Long-lived hosts must also reap an idle-exited worker.
    thread::spawn(move || {
        let _ = child.wait();
    });
    Ok(())
}

fn remaining(deadline: Instant) -> io::Result<Duration> {
    deadline
        .checked_duration_since(Instant::now())
        .filter(|d| !d.is_zero())
        .ok_or_else(|| io::Error::new(ErrorKind::TimedOut, InferenceWorkerDeadline))
}

fn wait_ready(stream: &UnixStream, flags: PollFlags, deadline: Instant) -> io::Result<()> {
    loop {
        let mut fds = [PollFd::new(stream.as_fd(), flags)];
        let timeout = PollTimeout::try_from(remaining(deadline)?).unwrap_or(PollTimeout::MAX);
        match poll(&mut fds, timeout) {
            Ok(0) | Err(Errno::EINTR) => continue,
            Ok(_) => return Ok(()),
            Err(error) => return Err(error.into()),
        }
    }
}

fn read_until(stream: &mut UnixStream, mut buffer: &mut [u8], deadline: Instant) -> io::Result<()> {
    stream.set_nonblocking(true)?;
    while !buffer.is_empty() {
        wait_ready(stream, PollFlags::POLLIN, deadline)?;
        match stream.read(buffer) {
            Ok(0) => return Err(io::Error::from(ErrorKind::UnexpectedEof)),
            Ok(n) => buffer = &mut buffer[n..],
            Err(e) if matches!(e.kind(), ErrorKind::Interrupted | ErrorKind::WouldBlock) => {}
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

fn read_frame<T: DeserializeOwned>(stream: &mut UnixStream, timeout: Duration) -> io::Result<T> {
    let deadline = Instant::now() + timeout;
    let mut header = [0; 4];
    read_until(stream, &mut header, deadline)?;
    let length = u32::from_be_bytes(header) as usize;
    if length > MAX_FRAME {
        return Err(invalid("inference frame exceeds 8 MiB"));
    }
    let mut body = vec![0; length];
    read_until(stream, &mut body, deadline)?;
    serde_json::from_slice(&body).map_err(io::Error::from)
}

struct BoundedFrame(Vec<u8>);

impl Write for BoundedFrame {
    fn write(&mut self, data: &[u8]) -> io::Result<usize> {
        if data.len() > MAX_FRAME - self.0.len() {
            return Err(invalid("inference frame exceeds 8 MiB"));
        }
        self.0.extend_from_slice(data);
        Ok(data.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn write_frame(
    stream: &mut UnixStream,
    value: &impl Serialize,
    timeout: Duration,
) -> io::Result<()> {
    let mut frame = BoundedFrame(Vec::new());
    serde_json::to_writer(&mut frame, value)?;
    let deadline = Instant::now() + timeout;
    stream.set_nonblocking(true)?;
    for mut bytes in [&(frame.0.len() as u32).to_be_bytes()[..], &frame.0[..]] {
        while !bytes.is_empty() {
            wait_ready(stream, PollFlags::POLLOUT, deadline)?;
            match stream.write(bytes) {
                Ok(0) => return Err(io::Error::from(ErrorKind::WriteZero)),
                Ok(n) => bytes = &bytes[n..],
                Err(e) if matches!(e.kind(), ErrorKind::Interrupted | ErrorKind::WouldBlock) => {}
                Err(e) => return Err(e),
            }
        }
    }
    Ok(())
}

// A blocked ONNX call cannot be cancelled in-process. Only the serving process exits;
// the kernel releases its lock and the next client replaces its stale socket.
struct OperationWatchdog {
    arm: SyncSender<Duration>,
    done: SyncSender<()>,
}

impl OperationWatchdog {
    fn new(expire: impl FnOnce() + Send + 'static) -> io::Result<Self> {
        let (arm, deadlines) = mpsc::sync_channel(0);
        let (done, completion) = mpsc::sync_channel(0);
        thread::Builder::new()
            .name("inference-watchdog".into())
            .spawn(move || {
                while let Ok(limit) = deadlines.recv() {
                    match completion.recv_timeout(limit) {
                        Ok(()) => {}
                        Err(RecvTimeoutError::Disconnected) => return,
                        Err(RecvTimeoutError::Timeout) => {
                            expire();
                            return;
                        }
                    }
                }
            })?;
        Ok(Self { arm, done })
    }

    fn run<T>(&self, limit: Duration, infer: impl FnOnce() -> MemoryResult<T>) -> MemoryResult<T> {
        self.arm
            .send(limit)
            .map_err(|_| io::Error::other("inference watchdog stopped"))?;
        let result = infer();
        self.done
            .send(())
            .map_err(|_| io::Error::other("inference watchdog expired"))?;
        result
    }
}

/// Serve only inference operations, serializing model access and retiring when its current idle deadline expires.
pub fn run_inference_worker(count_tokens: fn(&str) -> usize) -> MemoryResult<()> {
    // The launcher supplies an absolute cache, including on cold start. A direct invocation
    // must not let fastembed fall back to weights in an arbitrary current working directory.
    if explicit_cache()?.is_none() {
        return Err(invalid("direct inference worker requires an absolute model cache").into());
    }
    let dir = runtime_dir()?;
    let embedder = FastembedTextEmbedder::new()?;
    let reranker = FastembedReranker::new()?;
    let idle = env::var("ARTESIAN_EMBEDDER_IDLE_SECS")
        .ok()
        .and_then(|seconds| seconds.parse::<u32>().ok())
        .filter(|seconds| *seconds > 0)
        .map_or(IDLE, |seconds| Duration::from_secs(u64::from(seconds)));
    let watchdog = OperationWatchdog::new(|| std::process::exit(75))?;
    let mut embedder_ready = false;
    let mut reranker_ready = false;
    serve(&dir, idle, |request| {
        let model_ready = match &request {
            Request::Query(_) | Request::Passage(_) | Request::Passages(_) => {
                Some(&mut embedder_ready)
            }
            Request::Rank { .. } => Some(&mut reranker_ready),
            Request::TokenCounts(_) => None,
        };
        let limit = if model_ready.as_deref() == Some(&false) {
            COLD_MODEL
        } else {
            INFERENCE
        };
        let result = watchdog.run(limit, || match request {
            Request::Query(text) => embedder.embed_query(&text).map(Response::Vector),
            Request::Passage(text) => embedder.embed_passage(&text).map(Response::Vector),
            Request::Passages(texts) => {
                if texts.len() > MAX_DOCUMENTS {
                    return Err(invalid("too many passage inputs").into());
                }
                let refs: Vec<&str> = texts.iter().map(|text| text.as_ref()).collect();
                embedder.embed_passages(&refs).map(Response::Vectors)
            }
            Request::TokenCounts(texts) => {
                if texts.len() > MAX_DOCUMENTS {
                    return Err(invalid("too many token-count inputs").into());
                }
                Ok(Response::TokenCounts(
                    texts.iter().map(|text| count_tokens(text)).collect(),
                ))
            }
            Request::Rank {
                query,
                documents,
                limit,
            } => {
                if documents.len() > MAX_DOCUMENTS || limit > documents.len() {
                    return Err(invalid("invalid rerank dimensions").into());
                }
                let texts = documents.iter().map(|text| text.as_ref()).collect();
                reranker
                    .rank_documents(&query, texts, limit)
                    .map(Response::Ranked)
            }
        });
        if let Some(ready) = model_ready {
            *ready |= result.is_ok();
        }
        result
    })?;
    Ok(())
}

fn serve(
    dir: &Path,
    idle: Duration,
    infer: impl FnMut(Request<'_>) -> MemoryResult<Response>,
) -> io::Result<()> {
    let Some(_owner) = try_lock(&dir.join("owner.lock"))? else {
        return Ok(());
    };
    let path = dir.join(SOCKET);
    match fs::symlink_metadata(&path) {
        Ok(meta) if meta.file_type().is_socket() && meta.uid() == Uid::effective().as_raw() => {
            fs::remove_file(&path)?
        }
        Ok(_) => return Err(invalid("refusing to replace non-socket inference path")),
        Err(e) if e.kind() == ErrorKind::NotFound => {}
        Err(e) => return Err(e),
    }
    let listener = UnixListener::bind(&path)?;
    fs::set_permissions(&path, fs::Permissions::from_mode(0o600))?;
    let monitor = pressure::Monitor::system();
    let result = serve_listener(&listener, idle, monitor.as_ref(), infer);
    fs::remove_file(path)?;
    result
}

fn serve_listener(
    listener: &UnixListener,
    idle: Duration,
    mut monitor: Option<&pressure::Monitor>,
    mut infer: impl FnMut(Request<'_>) -> MemoryResult<Response>,
) -> io::Result<()> {
    let mut last_completed = Instant::now();
    let mut fds = vec![PollFd::new(listener.as_fd(), PollFlags::POLLIN)];
    if let Some(monitor) = monitor {
        fds.push(PollFd::new(monitor.fd(), PollFlags::POLLIN));
    }
    loop {
        let level = monitor.map_or(pressure::Level::Normal, pressure::Monitor::level);
        let remaining = level
            .idle_window(idle)
            .saturating_sub(last_completed.elapsed());
        // poll takes whole milliseconds. Round up so an unexpired deadline
        // never spins, and recheck when a very long configured timeout is split.
        let millis = remaining.as_nanos().div_ceil(1_000_000);
        let timeout = PollTimeout::try_from(millis).unwrap_or(PollTimeout::MAX);
        match poll(&mut fds, timeout) {
            Ok(0) if remaining.is_zero() => return Ok(()),
            Ok(0) | Err(Errno::EINTR) => continue,
            Err(e) => return Err(e.into()),
            Ok(_) => (),
        }
        let failure = PollFlags::POLLERR | PollFlags::POLLHUP | PollFlags::POLLNVAL;
        if let Some(current) = monitor {
            let events = fds[1].revents().unwrap_or(PollFlags::empty());
            if events.intersects(failure)
                || (events.contains(PollFlags::POLLIN) && current.consume_wake().is_err())
            {
                // A failed subscription must not spin or retain a stale pressure limit.
                fds.pop();
                monitor = None;
            }
        }
        // Already queued clients win even if pressure shortened an expired
        // deadline. The callback never interrupts a running model operation.
        let listener_events = fds[0].revents().unwrap_or(PollFlags::empty());
        if listener_events.intersects(failure) {
            return Err(io::Error::other("inference listener closed"));
        }
        if !listener_events.contains(PollFlags::POLLIN) {
            continue;
        }
        let (mut stream, _) = listener.accept()?;
        if authenticate(&stream).is_err() {
            continue;
        }
        // Handle up to MAX_REQUESTS_PER_CONN follow-up requests on the same authenticated stream
        // while idle timeout and total burst wall time are capped, so pipelined callers skip
        // reconnect/getpeereid without starving queued 2s token-count clients.
        let conn_started = Instant::now();
        for request_index in 0..MAX_REQUESTS_PER_CONN {
            if request_index > 0 && conn_started.elapsed() >= KEEPALIVE_BURST_MAX {
                break;
            }
            let timeout = if request_index == 0 {
                REQUEST_IO
            } else {
                KEEPALIVE_IDLE
            };
            let response = match read_frame::<Request>(&mut stream, timeout) {
                Ok(request) => infer(request).unwrap_or_else(|e| Response::Error(e.to_string())),
                Err(_) => break,
            };
            if write_frame(&mut stream, &response, REQUEST_IO).is_err() {
                break;
            }
            last_completed = Instant::now();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use artesian_test_support::TempDir;
    use std::sync::{
        Arc, Barrier, Mutex,
        atomic::{AtomicUsize, Ordering},
    };

    #[test]
    fn watchdog_disarms_completed_work_and_expires_a_stalled_operation() {
        let (expired, observed) = mpsc::channel();
        let watchdog = OperationWatchdog::new(move || expired.send(()).unwrap()).unwrap();
        assert_eq!(watchdog.run(Duration::from_secs(1), || Ok(42)).unwrap(), 42);
        assert!(observed.try_recv().is_err());
        watchdog.arm.send(Duration::from_millis(20)).unwrap();
        observed.recv_timeout(Duration::from_secs(2)).unwrap();
        assert!(watchdog.done.send(()).is_err());
    }

    #[test]
    fn concurrent_clients_launch_once_and_recover_a_stale_socket() {
        let temp = TempDir::new("i");
        let dir = temp.path();
        // An unclean process exit leaves its bound Unix socket behind.
        drop(UnixListener::bind(dir.join(SOCKET)).unwrap());
        let launches = AtomicUsize::new(0);
        let workers = Mutex::new(Vec::new());
        let clients = 12;
        let gate = Arc::new(Barrier::new(clients));
        thread::scope(|scope| {
            for _ in 0..clients {
                let gate = gate.clone();
                let launches = &launches;
                let workers = &workers;
                scope.spawn(move || {
                    gate.wait();
                    let mut stream = connect_or_start(dir, STARTUP, || {
                        launches.fetch_add(1, Ordering::SeqCst);
                        let path = dir.to_owned();
                        workers.lock().unwrap().push(thread::spawn(move || {
                            serve(&path, Duration::from_millis(300), |request| {
                                assert!(
                                    matches!(request, Request::Query(text) if text == "sample")
                                );
                                Ok(Response::Vector(vec![0.25]))
                            })
                            .unwrap()
                        }));
                        Ok(())
                    })
                    .unwrap();
                    write_frame(&mut stream, &Request::Query("sample".into()), REQUEST_IO).unwrap();
                    let reply: Response = read_frame(&mut stream, REQUEST_IO).unwrap();
                    assert!(matches!(reply, Response::Vector(v) if v == [0.25]));
                });
            }
        });
        assert_eq!(launches.load(Ordering::SeqCst), 1);
        for worker in workers.into_inner().unwrap() {
            worker.join().unwrap();
        }
        assert!(!dir.join(SOCKET).exists());
        assert!(try_lock(&dir.join("owner.lock")).unwrap().is_some());
    }

    #[test]
    fn retiring_owner_blocks_launch_until_unlocked_and_observes_startup_deadline() {
        let temp = TempDir::new("or");
        let dir = temp.path();
        let owner = try_lock(&dir.join("owner.lock")).unwrap().unwrap();
        // Recreate the retirement interval where the socket is gone but the
        // old process still owns the model. A stuck owner must time out.
        let timeout = Duration::from_millis(70);
        let start = Instant::now();
        let err = connect_or_start(dir, timeout, || panic!("spawn while owner held")).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::TimedOut);
        assert!(MemoryError::from(err).is_inference_worker_deadline());
        assert!(start.elapsed() >= timeout);
        assert!(start.elapsed() < Duration::from_secs(2));

        let launches = AtomicUsize::new(0);
        let worker = Mutex::new(None);
        thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| {
                    let mut stream = connect_or_start(dir, STARTUP, || {
                        launches.fetch_add(1, Ordering::SeqCst);
                        let path = dir.to_owned();
                        *worker.lock().unwrap() = Some(thread::spawn(move || {
                            serve(&path, Duration::from_millis(300), |_| {
                                Ok(Response::TokenCounts(vec![1]))
                            })
                            .unwrap();
                        }));
                        Ok(())
                    })
                    .unwrap();
                    write_frame(&mut stream, &Request::TokenCounts(vec![]), REQUEST_IO).unwrap();
                    let reply: Response = read_frame(&mut stream, REQUEST_IO).unwrap();
                    assert!(matches!(reply, Response::TokenCounts(counts) if counts == [1]));
                });
            }
            // The elected caller now spans the exact unlink/unlock interval.
            let wait = Instant::now() + Duration::from_secs(2);
            while try_lock(&dir.join("start.lock")).unwrap().is_some() {
                assert!(Instant::now() < wait, "no client took the launch election");
                thread::yield_now();
            }
            assert_eq!(launches.load(Ordering::SeqCst), 0);
            drop(owner);
        });
        assert_eq!(launches.load(Ordering::SeqCst), 1);
        worker.into_inner().unwrap().unwrap().join().unwrap();
    }

    #[test]
    fn unavailable_pressure_monitor_keeps_the_configured_idle_timeout() {
        let temp = TempDir::new("pf");
        let listener = UnixListener::bind(temp.join(SOCKET)).unwrap();
        let idle = Duration::from_millis(45);
        let start = Instant::now();
        serve_listener(&listener, idle, None, |_| unreachable!()).unwrap();
        assert!(start.elapsed() >= idle);
    }

    #[test]
    fn delayed_critical_event_retires_an_already_idle_worker() {
        let temp = TempDir::new("pl");
        let listener = UnixListener::bind(temp.join(SOCKET)).unwrap();
        let (monitor, notify) = pressure::Monitor::pair().unwrap();
        let (done, exited) = mpsc::channel();
        let (started, ready) = mpsc::channel();
        thread::scope(|scope| {
            scope.spawn(|| {
                started.send(()).unwrap();
                serve_listener(
                    &listener,
                    Duration::from_secs(30),
                    Some(&monitor),
                    |_| unreachable!(),
                )
                .unwrap();
                done.send(()).unwrap();
            });
            ready.recv().unwrap();
            notify.publish(pressure::Level::Critical);
            notify.publish(pressure::Level::Normal);
            thread::sleep(Duration::from_millis(5200));
            assert!(exited.try_recv().is_err());
            notify.publish(pressure::Level::Critical);
            exited.recv_timeout(Duration::from_secs(2)).unwrap();
        });
    }

    #[test]
    fn busy_worker_finishes_and_serves_queued_work_before_starting_an_idle_window() {
        let temp = TempDir::new("pq");
        let path = temp.join(SOCKET);
        let listener = UnixListener::bind(&path).unwrap();
        let (monitor, notify) = pressure::Monitor::pair().unwrap();
        let (started, busy) = mpsc::channel();
        let (resume, permit) = mpsc::channel();
        let idle = Duration::from_millis(100);
        let connect = || {
            let mut socket = UnixStream::connect(&path).unwrap();
            write_frame(&mut socket, &Request::Query("sample".into()), REQUEST_IO).unwrap();
            socket
        };
        let mut first = connect();
        thread::scope(|scope| {
            let worker = scope.spawn(move || {
                let mut count = 0;
                serve_listener(&listener, idle, Some(&monitor), |_| {
                    count += 1;
                    if count == 1 {
                        started.send(()).unwrap();
                        permit.recv_timeout(Duration::from_secs(5)).unwrap();
                    }
                    Ok(Response::TokenCounts(vec![count]))
                })
                .unwrap();
                count
            });
            busy.recv_timeout(Duration::from_secs(3)).unwrap();
            notify.publish(pressure::Level::Critical);
            let mut queued = connect();
            thread::sleep(idle + Duration::from_millis(25));
            resume.send(()).unwrap();
            for (index, client) in [&mut first, &mut queued].into_iter().enumerate() {
                let reply: Response = read_frame(client, REQUEST_IO).unwrap();
                assert!(matches!(reply, Response::TokenCounts(count) if count == [index + 1]));
            }
            notify.publish(pressure::Level::Normal);
            let reply: Response = read_frame(&mut connect(), REQUEST_IO).unwrap();
            assert!(matches!(reply, Response::TokenCounts(count) if count == [3]));
            assert_eq!(worker.join().unwrap(), 3);
        });
    }

    #[test]
    fn owner_lock_prevents_a_second_listener_and_preserves_unrelated_paths() {
        let temp = TempDir::new("inference-owner");
        let dir = temp.path();
        let path = dir.join(SOCKET);
        fs::write(&path, "keep").unwrap();
        let lock = try_lock(&dir.join("owner.lock")).unwrap().unwrap();
        serve(dir, Duration::ZERO, |_| unreachable!()).unwrap();
        drop(lock);
        assert!(serve(dir, Duration::ZERO, |_| unreachable!()).is_err());
        assert_eq!(fs::read_to_string(path).unwrap(), "keep");
    }

    #[test]
    fn runtime_directory_rejects_symlinks_and_shared_permissions() {
        let temp = TempDir::new("inference-permissions");
        let dir = temp.join("private");
        private_dir(&dir).unwrap();
        let link = temp.join("redirect");
        std::os::unix::fs::symlink(&dir, &link).unwrap();
        assert_eq!(
            private_dir(&link).unwrap_err().kind(),
            ErrorKind::PermissionDenied
        );
        fs::set_permissions(&dir, fs::Permissions::from_mode(0o755)).unwrap();
        assert_eq!(
            private_dir(&dir).unwrap_err().kind(),
            ErrorKind::PermissionDenied
        );
    }

    #[test]
    fn frames_reject_truncation_oversize_and_stalled_clients() {
        let (mut client, mut server) = UnixStream::pair().unwrap();
        authenticate(&client).unwrap();
        client.write_all(&u32::MAX.to_be_bytes()).unwrap();
        assert_eq!(
            read_frame::<Response>(&mut server, REQUEST_IO)
                .err()
                .unwrap()
                .kind(),
            ErrorKind::InvalidData
        );
        client.write_all(&2u32.to_be_bytes()).unwrap();
        client.write_all(b"{").unwrap();
        let err = read_frame::<Response>(&mut server, Duration::from_millis(40))
            .err()
            .unwrap();
        assert!(matches!(
            err.kind(),
            ErrorKind::WouldBlock | ErrorKind::TimedOut
        ));
        drop(client);
        assert_eq!(
            read_frame::<Response>(&mut server, REQUEST_IO)
                .err()
                .unwrap()
                .kind(),
            ErrorKind::UnexpectedEof
        );
    }

    #[test]
    fn truncate_rerank_passage_respects_utf8_boundaries() {
        assert_eq!(truncate_rerank_passage(""), "");
        let short_ascii = "short passage";
        assert_eq!(truncate_rerank_passage(short_ascii), short_ascii);

        let long_ascii = "a".repeat(MAX_RERANK_PASSAGE_CHARS + 250);
        let truncated_ascii = truncate_rerank_passage(&long_ascii);
        assert_eq!(truncated_ascii.chars().count(), MAX_RERANK_PASSAGE_CHARS);
        assert_eq!(truncated_ascii.len(), MAX_RERANK_PASSAGE_CHARS);

        let cyrillic = "д".repeat(MAX_RERANK_PASSAGE_CHARS + 120);
        let truncated_cyrillic = truncate_rerank_passage(&cyrillic);
        assert_eq!(truncated_cyrillic.chars().count(), MAX_RERANK_PASSAGE_CHARS);
        assert_eq!(truncated_cyrillic.len(), MAX_RERANK_PASSAGE_CHARS * 2);

        let mut mixed = "x".repeat(MAX_RERANK_PASSAGE_CHARS - 2);
        mixed.push_str("🚀🎉🔥");
        let truncated_mixed = truncate_rerank_passage(&mixed);
        assert_eq!(truncated_mixed.chars().count(), MAX_RERANK_PASSAGE_CHARS);
        assert!(truncated_mixed.ends_with("🚀🎉"));
    }

    #[test]
    fn rerank_timeout_defaults_and_clamps() {
        assert_eq!(
            parse_rerank_timeout_ms(None),
            Duration::from_millis(DEFAULT_RERANK_TIMEOUT_MS)
        );
        assert_eq!(
            parse_rerank_timeout_ms(Some("invalid")),
            Duration::from_millis(DEFAULT_RERANK_TIMEOUT_MS)
        );
        assert_eq!(
            parse_rerank_timeout_ms(Some("10")),
            Duration::from_millis(MIN_RERANK_TIMEOUT_MS)
        );
        assert_eq!(
            parse_rerank_timeout_ms(Some("999999")),
            Duration::from_millis(MAX_RERANK_TIMEOUT_MS)
        );
        assert_eq!(
            parse_rerank_timeout_ms(Some(" 7500 ")),
            Duration::from_millis(7_500)
        );
    }

    #[test]
    fn keepalive_cap_prevents_chatty_client_starvation() {
        let temp = TempDir::new("ipc-fairness");
        let dir = temp.path().join("sock");
        std::fs::create_dir_all(&dir).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o700)).unwrap();
        }
        let socket_path = dir.join(SOCKET);
        let listener = UnixListener::bind(&socket_path).unwrap();
        let server = std::thread::spawn(move || {
            serve_listener(
                &listener,
                Duration::from_millis(300),
                None,
                |req| match req {
                    Request::Query(_) => Ok(Response::Vector(vec![1.0])),
                    _ => Err(MemoryError::Backend("unsupported".into())),
                },
            )
        });

        let mut chatty = UnixStream::connect(&socket_path).unwrap();
        let mut second_handle = None;
        for i in 0..MAX_REQUESTS_PER_CONN {
            write_frame(
                &mut chatty,
                &Request::Query(Cow::Borrowed("ping")),
                REQUEST_IO,
            )
            .unwrap();
            let resp: Response = read_frame(&mut chatty, REQUEST_IO).unwrap();
            assert!(matches!(resp, Response::Vector(_)));
            if i == 0 {
                let path = socket_path.clone();
                second_handle = Some(std::thread::spawn(move || {
                    let start = Instant::now();
                    let mut peer = UnixStream::connect(path).unwrap();
                    write_frame(
                        &mut peer,
                        &Request::Query(Cow::Borrowed("peer")),
                        REQUEST_IO,
                    )
                    .unwrap();
                    let resp: Response = read_frame(&mut peer, REQUEST_IO).unwrap();
                    assert!(matches!(resp, Response::Vector(_)));
                    start.elapsed()
                }));
            }
        }
        // After MAX_REQUESTS_PER_CONN, the server closes chatty and serves the queued peer promptly.
        let elapsed = second_handle.unwrap().join().unwrap();
        assert!(
            elapsed < Duration::from_secs(2),
            "second client starved for {elapsed:?}"
        );
        let _ = server.join();
    }
}
