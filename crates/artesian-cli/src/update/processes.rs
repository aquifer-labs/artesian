// SPDX-License-Identifier: Apache-2.0

use std::{
    fs::{self, File},
    io,
    path::PathBuf,
    time::Duration,
};

#[cfg(unix)]
use std::os::unix::fs::MetadataExt;

#[cfg(target_os = "linux")]
use std::time::Instant;

#[cfg(unix)]
use nix::unistd::geteuid;

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(super) struct ImageId {
    #[cfg(unix)]
    device: u64,
    #[cfg(unix)]
    inode: u64,
    #[cfg(not(unix))]
    len: u64,
    #[cfg(not(unix))]
    modified: Option<std::time::SystemTime>,
}

impl ImageId {
    pub(super) fn from_metadata(metadata: &fs::Metadata) -> Self {
        #[cfg(unix)]
        {
            Self {
                device: metadata.dev(),
                inode: metadata.ino(),
            }
        }
        #[cfg(not(unix))]
        {
            Self {
                len: metadata.len(),
                modified: metadata.modified().ok(),
            }
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Owner {
    uid: u32,
    started: (u64, u64),
}

#[derive(Clone, Debug)]
pub(super) struct ProcessImage {
    pub(super) pid: u32,
    pub(super) id: ImageId,
    pub(super) path: PathBuf,
    owner: Owner,
    pub(super) stdio_mcp: bool,
    #[cfg(target_os = "linux")]
    handle: Option<std::sync::Arc<std::os::fd::OwnedFd>>,
}

impl ProcessImage {
    fn same_instance(&self, other: &Self) -> bool {
        self.pid == other.pid
            && self.owner == other.owner
            && self.id == other.id
            && self.path == other.path
            && self.stdio_mcp == other.stdio_mcp
    }

    pub(super) fn open_image(&self) -> io::Result<File> {
        #[cfg(target_os = "linux")]
        let path = PathBuf::from(format!("/proc/{}/exe", self.pid));
        #[cfg(not(target_os = "linux"))]
        let path = &self.path;
        let file = File::open(path)?;
        if ImageId::from_metadata(&file.metadata()?) != self.id {
            return Err(io::Error::other("executable image changed"));
        }
        Ok(file)
    }
}

/// Check the actual invocation role rather than inferring it from a binary or process title.
fn stdio_mcp(argv: &[String]) -> bool {
    let Some(executable) = argv.first() else {
        return false;
    };
    let name = std::path::Path::new(executable)
        .file_name()
        .and_then(|name| name.to_str());
    let is_mcp = name.is_some_and(|n| {
        n.eq_ignore_ascii_case("artesian-mcp") || n.eq_ignore_ascii_case("artesian-mcp.exe")
    });
    if !is_mcp {
        return false;
    }
    for (index, arg) in argv.iter().enumerate().skip(1) {
        if arg == aquifer::INFERENCE_WORKER_ARG {
            return false;
        }
        if arg == "--transport" && argv.get(index + 1).map(String::as_str) != Some("stdio") {
            return false;
        }
        if let Some(transport) = arg.strip_prefix("--transport=")
            && transport != "stdio"
        {
            return false;
        }
    }
    true
}

#[cfg(target_os = "linux")]
fn process_owner(pid: u32) -> io::Result<Owner> {
    let root = PathBuf::from(format!("/proc/{pid}"));
    let stat = fs::read_to_string(root.join("stat"))?;
    let fields = stat
        .rsplit_once(") ")
        .map(|(_, rest)| rest)
        .ok_or_else(|| io::Error::other("malformed process stat"))?;
    if fields.starts_with("Z ") {
        return Err(io::Error::new(io::ErrorKind::NotFound, "process exited"));
    }
    let started: u64 = fields
        .split_whitespace()
        .nth(19)
        .ok_or_else(|| io::Error::other("missing process start time"))?
        .parse()
        .map_err(io::Error::other)?;
    let status = fs::read_to_string(root.join("status"))?;
    let own = geteuid().as_raw();
    let mut uid = status
        .lines()
        .find_map(|line| line.strip_prefix("Uid:"))
        .ok_or_else(|| io::Error::other("missing process owner"))?
        .split_whitespace();
    let expected = own.to_string();
    if uid.next() != Some(&expected) || uid.next() != Some(&expected) {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "process belongs to another user",
        ));
    }
    Ok(Owner {
        uid: own,
        started: (started, 0),
    })
}

#[cfg(target_os = "linux")]
pub(super) fn observe(pid: u32, _: Option<&ProcessImage>) -> io::Result<ProcessImage> {
    let native = i32::try_from(pid)
        .ok()
        .and_then(rustix::process::Pid::from_raw)
        .ok_or_else(|| io::Error::other("invalid process identifier"))?;
    // Pin the candidate from its first inspection through the final signal.
    let handle = rustix::process::pidfd_open(native, rustix::process::PidfdFlags::empty())
        .ok()
        .map(std::sync::Arc::new);
    let owner = process_owner(pid)?;
    let root = PathBuf::from(format!("/proc/{pid}"));
    let path = fs::read_link(root.join("exe"))?;
    let id = ImageId::from_metadata(&fs::metadata(root.join("exe"))?);
    let argv = super::read_proc_cmdline(&root.join("cmdline"));
    let has_pipe = |fd| {
        fs::read_link(root.join("fd").join(fd))
            .is_ok_and(|descriptor| descriptor.to_string_lossy().starts_with("pipe:["))
    };
    let stdio_mcp = stdio_mcp(&argv) && has_pipe("0") && has_pipe("1");
    if process_owner(pid)? != owner
        || ImageId::from_metadata(&fs::metadata(root.join("exe"))?) != id
    {
        return Err(io::Error::other(
            "process identity changed while inspecting it",
        ));
    }
    Ok(ProcessImage {
        pid,
        owner,
        id,
        path,
        stdio_mcp,
        handle,
    })
}

#[cfg(target_os = "macos")]
fn process_owner(pid: u32) -> io::Result<Owner> {
    use libproc::{bsd_info::BSDInfo, proc_pid::pidinfo};

    let pid = i32::try_from(pid)
        .ok()
        .filter(|pid| *pid > 0)
        .ok_or_else(|| io::Error::other("invalid process identifier"))?;
    let info = pidinfo::<BSDInfo>(pid, 0).map_err(|error| {
        if nix::sys::signal::kill(nix::unistd::Pid::from_raw(pid), None)
            == Err(nix::errno::Errno::ESRCH)
        {
            io::Error::new(io::ErrorKind::NotFound, "process exited")
        } else {
            io::Error::other(error)
        }
    })?;
    // Darwin's process state SZOMB is 5 (sys/proc.h).
    if info.pbi_status == 5 {
        return Err(io::Error::new(io::ErrorKind::NotFound, "process exited"));
    }
    let own = geteuid().as_raw();
    if info.pbi_uid != own || info.pbi_ruid != own {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "process belongs to another user",
        ));
    }
    Ok(Owner {
        uid: own,
        started: (info.pbi_start_tvsec, info.pbi_start_tvusec),
    })
}

#[cfg(target_os = "macos")]
#[derive(Debug, Default)]
struct LsofFile {
    fd: Vec<u8>,
    kind: Vec<u8>,
    device: Option<u64>,
    inode: Option<u64>,
    path: Option<PathBuf>,
}

#[cfg(target_os = "macos")]
fn lsof_files(output: &[u8], pid: u32) -> Option<Vec<LsofFile>> {
    use std::{ffi::OsStr, os::unix::ffi::OsStrExt};

    let mut fields = output.split(|byte| *byte == 0);
    if fields.next()? != format!("p{pid}").as_bytes() {
        return None;
    }
    let mut files = Vec::new();
    for field in fields {
        let field = field.strip_prefix(b"\n").unwrap_or(field);
        match field.split_first() {
            None => (),
            Some((b'f', value)) => files.push(LsofFile {
                fd: value.to_vec(),
                ..Default::default()
            }),
            Some((b'p', _)) => return None,
            Some((key, value)) => {
                let file = files.last_mut()?;
                match key {
                    b't' => file.kind = value.to_vec(),
                    b'D' => {
                        file.device = u64::from_str_radix(
                            std::str::from_utf8(value.strip_prefix(b"0x")?).ok()?,
                            16,
                        )
                        .ok()
                    }
                    b'i' => file.inode = std::str::from_utf8(value).ok()?.parse().ok(),
                    b'n' => file.path = Some(PathBuf::from(OsStr::from_bytes(value))),
                    _ => (),
                }
            }
        }
    }
    Some(files)
}

#[cfg(target_os = "macos")]
pub(super) fn observe(pid: u32, previous: Option<&ProcessImage>) -> io::Result<ProcessImage> {
    use std::process::Command;

    let owner = process_owner(pid)?;
    let native_pid = i32::try_from(pid).map_err(io::Error::other)?;
    let pid_text = pid.to_string();
    // Darwin's comm field renders argv[0] separately. In args, spaces in the
    // executable path are indistinguishable from argument separators.
    let ps = |field| {
        let output = Command::new("/bin/ps")
            .args(["-ww", "-p", &pid_text, "-o", field])
            .env("LC_ALL", "C")
            .output()
            .ok()?;
        if !output.status.success() {
            return None;
        }
        let output = String::from_utf8(output.stdout).ok()?;
        let line = output.strip_suffix('\n')?;
        (!line.contains('\n')).then(|| line.to_owned())
    };
    let role = (|| {
        let executable = ps("comm=")?;
        let command = ps("args=")?;
        let args = command.strip_prefix(&executable)?;
        if !args.is_empty() && !args.starts_with(' ') {
            return None;
        }
        let argv = std::iter::once(executable)
            .chain(args.split_whitespace().map(str::to_string))
            .collect::<Vec<_>>();
        Some(stdio_mcp(&argv))
    })()
    .unwrap_or(false);
    let kernel_path = libproc::proc_pid::pidpath(native_pid)
        .ok()
        .map(PathBuf::from);
    let previous = previous.filter(|image| image.owner == owner);
    // proc_pidpath identifies the main executable vnode. If the file was removed during
    // this update, revalidate the previously identified main image against its live mapping.
    let path = kernel_path
        .as_ref()
        .or_else(|| previous.map(|image| &image.path))
        .ok_or_else(|| io::Error::other("kernel could not identify the main executable"))?;
    let output = Command::new("/usr/sbin/lsof")
        .args([
            "-nP",
            "-w",
            "-a",
            "-p",
            &pid_text,
            "-d",
            "txt,0,1",
            "-F0pftDin",
        ])
        .env("LC_ALL", "C")
        .output()?;
    if !output.status.success() {
        return Err(io::Error::other(
            "could not inspect main executable mapping",
        ));
    }
    let files = lsof_files(&output.stdout, pid)
        .ok_or_else(|| io::Error::other("unrecognized executable mapping"))?;
    let mut mappings = files.iter().filter_map(|file| {
        (file.fd == b"txt" && file.kind == b"REG" && file.path.as_ref() == Some(path))
            .then_some(())?;
        Some(ImageId {
            device: file.device?,
            inode: file.inode?,
        })
    });
    let id = mappings
        .next()
        .ok_or_else(|| io::Error::other("main executable mapping unavailable"))?;
    if !mappings.all(|mapping| mapping == id)
        || (kernel_path.is_none() && previous.is_none_or(|image| image.id != id))
    {
        return Err(io::Error::other("main executable mapping ambiguous"));
    }
    let has_pipe = |fd: &[u8]| {
        files
            .iter()
            .any(|file| file.fd == fd && file.kind == b"PIPE")
    };
    let stdio_mcp = role && has_pipe(b"0") && has_pipe(b"1");
    if process_owner(pid)? != owner {
        return Err(io::Error::other(
            "process identity changed while inspecting it",
        ));
    }
    Ok(ProcessImage {
        pid,
        owner,
        id,
        path: path.clone(),
        stdio_mcp,
    })
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Termination {
    Exited,
    ExitUnconfirmed,
}

fn revalidate(expected: &ProcessImage) -> io::Result<()> {
    let actual = observe(expected.pid, Some(expected))?;
    if !expected.same_instance(&actual) || !actual.stdio_mcp {
        return Err(io::Error::other(
            "process ownership, role or image changed; skipped",
        ));
    }
    Ok(())
}

#[cfg(target_os = "linux")]
pub(super) fn terminate(expected: &ProcessImage, grace: Duration) -> io::Result<Termination> {
    let handle = expected
        .handle
        .as_ref()
        .ok_or_else(|| io::Error::other("process identity handle unavailable"))?;
    revalidate(expected)?;
    rustix::process::pidfd_send_signal(handle, rustix::process::Signal::TERM)?;

    let deadline = Instant::now() + grace;
    loop {
        match process_owner(expected.pid) {
            Ok(owner) if owner != expected.owner => return Ok(Termination::Exited),
            Err(error) if error.kind() == io::ErrorKind::NotFound => {
                return Ok(Termination::Exited);
            }
            Err(_) => return Ok(Termination::ExitUnconfirmed),
            Ok(_) if Instant::now() >= deadline => return Ok(Termination::ExitUnconfirmed),
            Ok(_) => std::thread::sleep(Duration::from_millis(50)),
        }
    }
}

#[cfg(target_os = "macos")]
pub(super) fn terminate(expected: &ProcessImage, grace: Duration) -> io::Result<Termination> {
    use nix::{
        sys::{
            event::{EventFilter, EventFlag, FilterFlag, KEvent, Kqueue},
            signal::{Signal, kill},
            time::TimeSpec,
        },
        unistd::Pid,
    };

    let pid = i32::try_from(expected.pid).map_err(io::Error::other)?;
    let watch = KEvent::new(
        expected.pid as usize,
        EventFilter::EVFILT_PROC,
        EventFlag::EV_ADD | EventFlag::EV_ONESHOT,
        FilterFlag::NOTE_EXIT | FilterFlag::NOTE_EXEC,
        0,
        0,
    );
    let queue = Kqueue::new().map_err(io::Error::other)?;
    let poll = *TimeSpec::new(0, 0).as_ref();
    queue
        .kevent(&[watch], &mut [], Some(poll))
        .map_err(io::Error::other)?;
    revalidate(expected)?;
    let mut events = [watch];
    if queue
        .kevent(&[], &mut events, Some(poll))
        .map_err(io::Error::other)?
        != 0
        || process_owner(expected.pid)? != expected.owner
    {
        return Err(io::Error::other("process identity changed before signal"));
    }

    // Darwin's public signal API accepts a numeric PID. Keep the final identity check
    // adjacent to this individual TERM, and use the registered process's event for exit.
    kill(Pid::from_raw(pid), Signal::SIGTERM).map_err(io::Error::other)?;
    let timeout = *TimeSpec::new(
        grace.as_secs().try_into().map_err(io::Error::other)?,
        grace.subsec_nanos().into(),
    )
    .as_ref();
    match queue.kevent(&[], &mut events, Some(timeout)) {
        Ok(1) if events[0].fflags().contains(FilterFlag::NOTE_EXIT) => Ok(Termination::Exited),
        _ => Ok(Termination::ExitUnconfirmed),
    }
}

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
pub(super) fn observe(_pid: u32, _previous: Option<&ProcessImage>) -> io::Result<ProcessImage> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "process inspection is not supported on this platform",
    ))
}

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
pub(super) fn terminate(_expected: &ProcessImage, _grace: Duration) -> io::Result<Termination> {
    Ok(Termination::ExitUnconfirmed)
}
