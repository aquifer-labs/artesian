// SPDX-License-Identifier: Apache-2.0

use std::{
    io::{BufRead, BufReader, Write},
    os::unix::{
        fs::symlink,
        process::{CommandExt, ExitStatusExt},
    },
    process::{Child, ChildStdin},
    sync::mpsc::{self, Receiver},
};

use artesian_test_support::TempDir;
use serde_json::{Value, json};

use super::*;

struct McpFixture {
    child: Child,
    input: ChildStdin,
    responses: Receiver<Value>,
}

impl McpFixture {
    fn start(mut command: Command, home: &Path, fixtures: &Path, group: i32) -> Self {
        fs::create_dir_all(home).unwrap();
        let mut child = command
            .args(["--backend", "files", "--root"])
            .arg(fixtures)
            .env_clear()
            .current_dir(home)
            .env("HOME", home)
            .env("XDG_CONFIG_HOME", home.join("config"))
            .env("XDG_DATA_HOME", home.join("data"))
            .env("XDG_CACHE_HOME", home.join("cache"))
            .process_group(group)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .expect("start owned MCP fixture");
        let input = child.stdin.take().unwrap();
        let output = child.stdout.take().unwrap();
        let (sender, responses) = mpsc::channel();
        std::thread::spawn(move || {
            for line in BufReader::new(output).lines().map_while(Result::ok) {
                if let Ok(result) = serde_json::from_str(&line)
                    && sender.send(result).is_err()
                {
                    break;
                }
            }
        });
        let mut mcp = Self {
            child,
            input,
            responses,
        };
        assert!(
            mcp.call(
                1,
                "initialize",
                json!({
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {"name": "update-test", "version": "1"}
                }),
            )["result"]["serverInfo"]["name"]
                .is_string()
        );
        mcp.send(json!({"jsonrpc": "2.0", "method": "notifications/initialized"}));
        mcp
    }

    fn send(&mut self, message: Value) {
        writeln!(self.input, "{message}").unwrap();
    }

    fn call(&mut self, id: u32, method: &str, params: Value) -> Value {
        self.send(json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params}));
        loop {
            let response = self
                .responses
                .recv_timeout(Duration::from_secs(8))
                .expect("owned MCP fixture responds");
            if response["id"] == id {
                return response;
            }
        }
    }

    fn assert_live(&mut self) {
        let response = self.call(2, "tools/list", json!({}));
        assert!(
            response["result"]["tools"]
                .as_array()
                .is_some_and(|tools| !tools.is_empty()),
            "{response}"
        );
    }

    fn pid(&self) -> u32 {
        self.child.id()
    }
}

impl Drop for McpFixture {
    fn drop(&mut self) {
        // Child handles are limited to processes started by this test.
        if self.child.try_wait().ok().flatten().is_none() {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }
}

fn copy_with_mcp_alias(source: &Path, bin: &Path) {
    fs::create_dir_all(bin).unwrap();
    fs::copy(source, bin.join("artesian")).unwrap();
    symlink("artesian", bin.join("artesian-mcp")).unwrap();
}

fn keg(cellar: &Path, version: &str, source: &Path) -> PathBuf {
    let keg = cellar.join(version);
    copy_with_mcp_alias(source, &keg.join("bin"));
    fs::write(
        keg.join("INSTALL_RECEIPT.json"),
        json!({"source": {"tap": "aquifer-labs/tap", "versions": {"stable": version}}}).to_string(),
    )
    .unwrap();
    keg
}

fn scoped_candidates(pids: &[u32]) -> Vec<RunningMcpProcess> {
    pids.iter()
        .map(|&pid| RunningMcpProcess {
            pid,
            pgid: None,
            exe: None,
            command: "artesian-mcp".to_string(),
        })
        .collect()
}

#[test]
#[ignore = "CI supplies checksummed Artesian 0.5.11 and 0.5.16 release artifacts"]
fn owned_homebrew_mcp_restarts_only_verified_old_image() {
    let old_release = env::var_os("ARTESIAN_UPDATE_TEST_OLD").expect("old release fixture");
    let current_release =
        env::var_os("ARTESIAN_UPDATE_TEST_CURRENT").expect("current release fixture");
    let fixture = TempDir::new("update-image");
    let root = fixture
        .path()
        .canonicalize()
        .unwrap()
        .join("brew with spaces");
    let brew = BrewInstall {
        cellar: root.join("Cellar/artesian"),
        prefix: root.join("opt/artesian"),
    };
    let old_keg = keg(&brew.cellar, "0.5.11", Path::new(&old_release));
    let current_keg = keg(&brew.cellar, "0.5.16", Path::new(&current_release));
    let copy_bin = root.join("separate/bin");
    copy_with_mcp_alias(Path::new(&current_release), &copy_bin);
    fs::create_dir_all(brew.prefix.parent().unwrap()).unwrap();
    symlink(&old_keg, &brew.prefix).unwrap();
    let wrapper = root.join("wrapper.sh");
    fs::write(&wrapper, "#!/bin/sh\nexec \"$@\"\n").unwrap();

    let mut through_wrapper = Command::new("/bin/sh");
    through_wrapper
        .arg(wrapper)
        .arg(brew.prefix.join("bin/artesian-mcp"));
    let mut old = McpFixture::start(
        through_wrapper,
        &root.join("old-home"),
        &root.join("old"),
        0,
    );
    let mut current = McpFixture::start(
        Command::new(current_keg.join("bin/artesian-mcp")),
        &root.join("current-home"),
        &root.join("current"),
        old.pid().try_into().unwrap(),
    );
    let mut copy = McpFixture::start(
        Command::new(copy_bin.join("artesian-mcp")),
        &root.join("copy-home"),
        &root.join("copy"),
        old.pid().try_into().unwrap(),
    );
    let pids = [old.pid(), current.pid(), copy.pid()];
    #[cfg(target_os = "macos")]
    {
        let listing = Command::new("/bin/ps")
            .args([
                "-c",
                "-p",
                &old.pid().to_string(),
                "-o",
                "pid=,pgid=,command=",
            ])
            .output()
            .unwrap();
        assert!(listing.status.success());
        let candidates =
            parse_ps_mcp_processes(std::str::from_utf8(&listing.stdout).unwrap(), false);
        assert_eq!(candidates.len(), 1);
        assert_eq!(candidates[0].pid, old.pid());
    }
    old.assert_live();
    let before = ReleaseCatalog::read(Some(&brew), None);
    let old_image = processes::observe(old.pid(), None).expect("old main image before cleanup");
    assert!(old_image.stdio_mcp);
    assert_eq!(
        before
            .running_version(&old_image)
            .map(|version| version.release.to_string()),
        Some("0.5.11".into())
    );

    // Install the new symlink and reproduce Homebrew cleanup of the old executable. Only
    // test-owned process IDs and paths are passed into the production inspection/TERM code.
    let replacement = root.join("opt/next");
    symlink(&current_keg, &replacement).unwrap();
    fs::rename(replacement, &brew.prefix).unwrap();
    let retained = classify_running_mcp_processes(
        scoped_candidates(&[old.pid()]),
        &ReleaseCatalog::read(Some(&brew), None),
        &BTreeMap::new(),
    );
    assert!(
        retained[0].restart.is_some(),
        "retained old keg is known on rerun"
    );
    fs::remove_dir_all(&old_keg).unwrap();
    let mut after = ReleaseCatalog::read(Some(&brew), None);
    let unverified =
        classify_running_mcp_processes(scoped_candidates(&[old.pid()]), &after, &BTreeMap::new());
    assert_eq!(unverified[0].binary_state, McpBinaryState::Unknown);
    assert!(unverified[0].restart.is_none());
    after.remember(before);
    let previous = BTreeMap::from([(old.pid(), old_image)]);
    let report = classify_running_mcp_processes(scoped_candidates(&pids), &after, &previous);
    assert_eq!(report[0].binary_state, McpBinaryState::Stale, "{report:?}");
    assert_eq!(
        report[1].binary_state,
        McpBinaryState::Current,
        "{report:?}"
    );
    assert_eq!(
        report[2].binary_state,
        McpBinaryState::Current,
        "{report:?}"
    );
    assert_eq!(
        report[2].runtime.unwrap().provenance,
        Provenance::IdenticalCopy
    );
    let targets: Vec<_> = report
        .iter()
        .filter_map(|status| status.restart.as_ref())
        .collect();
    assert_eq!(
        targets.iter().map(|target| target.pid).collect::<Vec<_>>(),
        [old.pid()]
    );

    let outcome = render_termination_outcome(targets.into_iter());
    assert!(outcome.contains("exited after SIGTERM"), "{outcome}");
    assert_eq!(old.child.wait().unwrap().signal(), Some(15));
    current.assert_live();
    copy.assert_live();
    let repeat = classify_running_mcp_processes(scoped_candidates(&pids), &after, &previous);
    assert!(repeat.iter().all(|status| status.restart.is_none()));
}
