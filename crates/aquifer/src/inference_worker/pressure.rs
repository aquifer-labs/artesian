// SPDX-License-Identifier: Apache-2.0

//! A macOS pressure event wakes the same poll that waits for inference requests.
//! Only the worker loop decides to exit, between completed requests.

use std::{
    io,
    os::{
        fd::{AsFd, BorrowedFd},
        unix::net::UnixDatagram,
    },
    sync::{
        Arc,
        atomic::{AtomicU8, Ordering},
    },
    time::Duration,
};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub(super) enum Level {
    Normal = 1,
    Warning = 2,
    Critical = 4,
}

impl Level {
    pub(super) fn idle_window(self, configured: Duration) -> Duration {
        match self {
            Self::Normal => configured,
            Self::Warning => configured.min(Duration::from_secs(30)),
            Self::Critical => configured.min(Duration::from_secs(5)),
        }
    }

    fn from_flags(flags: usize) -> Option<Self> {
        // Prefer the strongest event if libdispatch coalesced multiple flags.
        [Self::Critical, Self::Warning, Self::Normal]
            .into_iter()
            .find(|level| flags & *level as usize != 0)
    }
}

pub(super) struct Monitor {
    wake: UnixDatagram,
    latest: Arc<AtomicU8>,
    #[cfg(target_os = "macos")]
    source: Option<macos::Source>,
}

impl Monitor {
    pub(super) fn system() -> Option<Self> {
        #[cfg(target_os = "macos")]
        {
            Self::with_source(macos::SourceKind::MemoryPressure).ok()
        }
        #[cfg(not(target_os = "macos"))]
        {
            None
        }
    }

    #[cfg(target_os = "macos")]
    fn with_source(kind: macos::SourceKind) -> io::Result<Self> {
        let (mut monitor, notify) = Self::pair()?;
        monitor.source = Some(macos::Source::new(kind, notify)?);
        Ok(monitor)
    }

    #[cfg(any(target_os = "macos", test))]
    pub(super) fn pair() -> io::Result<(Self, Notifier)> {
        let (wake, send) = UnixDatagram::pair()?;
        wake.set_nonblocking(true)?;
        send.set_nonblocking(true)?;
        let latest = Arc::new(AtomicU8::new(Level::Normal as u8));
        Ok((
            Self {
                wake,
                latest: Arc::clone(&latest),
                #[cfg(target_os = "macos")]
                source: None,
            },
            Notifier { send, latest },
        ))
    }

    pub(super) fn fd(&self) -> BorrowedFd<'_> {
        self.wake.as_fd()
    }

    pub(super) fn level(&self) -> Level {
        Level::from_flags(self.latest.load(Ordering::Acquire).into()).unwrap_or(Level::Normal)
    }

    pub(super) fn consume_wake(&self) -> io::Result<()> {
        // Drain a bounded number. Further datagrams keep the poll readable.
        for _ in 0..32 {
            match self.wake.recv(&mut [0]) {
                Ok(_) => (),
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => break,
                Err(e) => return Err(e),
            }
        }
        Ok(())
    }
}

#[cfg(any(target_os = "macos", test))]
pub(super) struct Notifier {
    send: UnixDatagram,
    latest: Arc<AtomicU8>,
}

#[cfg(any(target_os = "macos", test))]
impl Notifier {
    pub(super) fn publish(&self, level: Level) {
        self.latest.store(level as u8, Ordering::Release);
        // A full socket already holds a wake. The atomically published value is
        // authoritative even if the worker has spent minutes in a native call.
        while let Err(e) = self.send.send(&[1]) {
            if e.kind() != io::ErrorKind::Interrupted {
                break;
            }
        }
    }
}

#[cfg(target_os = "macos")]
mod macos {
    use super::{Level, Notifier};
    use block2::RcBlock;
    use dispatch2::{
        _dispatch_source_type_memorypressure, DispatchObject, DispatchQueue, DispatchRetained,
        DispatchSource, dispatch_source_type_s,
    };
    use std::{io, ptr::NonNull, sync::Arc};

    pub(super) enum SourceKind {
        MemoryPressure,
        #[cfg(test)]
        TestData,
    }

    // dispatch2::DispatchSource::new currently asserts non-null. Keep the public
    // API's nullable result so an unavailable monitor leaves the regular idle timer.
    unsafe extern "C" {
        fn dispatch_source_create(
            kind: *const dispatch_source_type_s,
            handle: usize,
            mask: usize,
            queue: Option<&DispatchQueue>,
        ) -> Option<NonNull<DispatchSource>>;
    }

    pub(super) struct Source(Arc<DispatchRetained<DispatchSource>>);

    impl Source {
        pub(super) fn new(kind: SourceKind, notify: Notifier) -> io::Result<Self> {
            let (kind, mask) = match kind {
                SourceKind::MemoryPressure => (
                    &raw const _dispatch_source_type_memorypressure,
                    Level::Normal as usize | Level::Warning as usize | Level::Critical as usize,
                ),
                #[cfg(test)]
                SourceKind::TestData => (&raw const dispatch2::_dispatch_source_type_data_or, 0),
            };
            // SAFETY: Both are immutable system source type symbols accepting handle
            // zero and the masks above. A null queue selects libdispatch's default.
            let ptr = unsafe { dispatch_source_create(kind, 0, mask, None) }
                .ok_or_else(|| io::Error::other("could not create dispatch source"))?;
            // SAFETY: The create rule transferred exactly one retained reference.
            let source = Arc::new(unsafe { DispatchRetained::from_raw(ptr) });
            let weak = Arc::downgrade(&source);
            let block = RcBlock::new(move || {
                if let Some(level) = weak
                    .upgrade()
                    .and_then(|source| Level::from_flags(source.data()))
                {
                    notify.publish(level);
                }
            });
            // SAFETY: The source copies this non-null heap block. Its captures are
            // thread-safe and the weak reference prevents a source/handler cycle.
            unsafe { source.set_event_handler_with_block(RcBlock::as_ptr(&block)) };
            source.activate();
            Ok(Self(source))
        }

        #[cfg(test)]
        pub(super) fn simulate(&self, level: Level) {
            self.0.merge_data(level as usize);
        }
    }

    impl Drop for Source {
        fn drop(&mut self) {
            self.0.cancel();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn idle_caps_only_shorten_the_configured_window_and_normal_restores_it() {
        let normal = Duration::from_secs(300);
        assert_eq!(Level::Warning.idle_window(normal), Duration::from_secs(30));
        assert_eq!(Level::Critical.idle_window(normal), Duration::from_secs(5));
        assert_eq!(
            Level::Critical.idle_window(Duration::from_secs(2)),
            Duration::from_secs(2)
        );
        assert_eq!(
            Level::Warning.idle_window(Duration::from_secs(10)),
            Duration::from_secs(10)
        );
        assert_eq!(Level::Normal.idle_window(normal), normal);
        assert_eq!(Level::from_flags(6), Some(Level::Critical));
        assert_eq!(Level::from_flags(0), None);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn dispatch_delivers_events_without_system_pressure() {
        use nix::poll::{PollFd, PollFlags, poll};
        assert!(
            Monitor::system().is_some(),
            "native pressure source registration"
        );
        let monitor = Monitor::with_source(macos::SourceKind::TestData).unwrap();
        for expected in [Level::Warning, Level::Critical, Level::Normal] {
            monitor.source.as_ref().unwrap().simulate(expected);
            let mut fds = [PollFd::new(monitor.wake.as_fd(), PollFlags::POLLIN)];
            assert_eq!(poll(&mut fds, 2000u16).unwrap(), 1);
            monitor.consume_wake().unwrap();
            assert_eq!(monitor.level(), expected);
        }
    }
}
