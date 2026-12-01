#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Exercise real stdio MCP stores and recalls in disposable SQLite collections.

Usage: python3 benchmarks/tools/shared_inference_smoke.py ARTESIAN --cache TRUSTED_CACHE
Add --baseline OLD_ARTESIAN to measure one warmed client of the previous release first.
The test requires the pinned E5 model and runs on macOS and Linux. The 10 MB
per-client limit applies after all clients store and find. A second snapshot
records each client's footprint after the additional memory.context workload.
"""

import argparse
import asyncio
import json
import os
import platform
import re
import signal
import socket
import struct
import subprocess
import tempfile
import time
from pathlib import Path


def footprint(pid):
    if platform.system() == "Darwin":
        report = subprocess.check_output(
            ["footprint", "-f", "bytes", "--noCategories", "-p", str(pid)],
            text=True, timeout=30,
        )
        return int(re.search(r"phys_footprint:\s+(\d+) B", report).group(1))
    rollup = Path(f"/proc/{pid}/smaps_rollup").read_text()
    return int(re.search(r"^Pss:\s+(\d+) kB$", rollup, re.M).group(1)) * 1024


def worker_pid(directory, clients):
    # The kernel identifies the owner of the actual socket in this test's private directory.
    with socket.socket(socket.AF_UNIX) as probe:
        probe.settimeout(3)
        probe.connect(str(directory / "v1.sock"))
        if platform.system() == "Darwin":
            pid = probe.getsockopt(0, 0x002)  # sys/un.h LOCAL_PEERPID
        else:
            pid, uid, _ = struct.unpack("3i", probe.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))
            if uid != os.geteuid():
                raise RuntimeError("test socket peer belongs to another user")
    parent = int(subprocess.check_output(["ps", "-p", str(pid), "-o", "ppid="], text=True))
    if parent not in {client.proc.pid for client in clients if client.proc.returncode is None}:
        raise RuntimeError("worker is not a child of a live test MCP")
    return pid


def model_children(clients):
    # comm contains executable names only; inspect arguments only for this test's children.
    parents = {client.proc.pid for client in clients}
    rows = subprocess.check_output(["ps", "-axo", "pid=,ppid="], text=True)
    children = [int(pid) for pid, ppid in (row.split() for row in rows.splitlines()) if int(ppid) in parents]
    return [pid for pid in children if "--inference-worker" in subprocess.check_output(
        ["ps", "-p", str(pid), "-o", "command="], text=True
    ).split()]


def process_exists(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


async def wait_gone(pid, timeout):
    deadline = time.monotonic() + timeout
    while process_exists(pid):
        if time.monotonic() > deadline:
            raise RuntimeError(f"test process {pid} failed to exit")
        await asyncio.sleep(.1)


class Client:
    def __init__(self, process, index):
        self.proc = process
        self.project = f"project-{index}"
        self.collection = f"collection-{index % 2}"
        self.node = f"acceptance-{index}"
        self.content = f"Shared marker. The selected engine for {self.project} is fixture-{index}."
        self.serial = 0

    async def send(self, message):
        self.proc.stdin.write(json.dumps({"jsonrpc": "2.0", **message}).encode() + b"\n")
        await self.proc.stdin.drain()

    async def rpc(self, method, params):
        self.serial += 1
        await self.send({"method": method, "params": params, "id": self.serial})
        async with asyncio.timeout(240):
            while line := await self.proc.stdout.readline():
                reply = json.loads(line)
                if reply.get("id") != self.serial:
                    continue
                if "error" in reply:
                    raise RuntimeError(f"{method}: {reply['error']}")
                return reply["result"]
        raise RuntimeError(f"MCP closed before replying to {method}")

    async def setup(self):
        await self.rpc("initialize", {
            "protocolVersion": "2025-03-26", "capabilities": {},
            "clientInfo": {"name": "artesian-acceptance", "version": "1"},
        })
        await self.send({"method": "notifications/initialized"})

    async def tool(self, name, arguments):
        result = await self.rpc("tools/call", {"name": name, "arguments": arguments})
        if result.get("isError"):
            raise RuntimeError(f"{name}: {result.get('content')}")
        if "structuredContent" in result:
            return result["structuredContent"]
        return json.loads(result["content"][0]["text"])

    async def store(self):
        result = await self.tool("memory.store", {"content": self.content, "node_id": self.node})
        assert result["node_id"] == self.node

    async def recall(self):
        result = await self.tool("memory.find", {"query": "Shared marker selected engine", "limit": 10})
        assert result["scope_applied"]["project"] == self.project
        assert result["scope_applied"]["collection"] == self.collection
        assert [(hit["node_id"], hit["content"]) for hit in result["hits"]] == [(self.node, self.content)]

    async def close(self):
        if self.proc.returncode is None:
            self.proc.stdin.close()
        try:
            status = await asyncio.wait_for(self.proc.wait(), timeout=10)
        except TimeoutError:
            self.proc.kill()
            await self.proc.wait()
            raise RuntimeError("MCP did not exit after stdin EOF") from None
        assert status == 0, f"MCP exited with status {status}"


async def run(binary, cache, shared):
    with tempfile.TemporaryDirectory(prefix="art-infer-", dir="/tmp") as tmp:
        root = Path(tmp)
        # Both endpoints and all memory records are test-owned, including in an existing install.
        runtime = root / "run"
        runtime.mkdir(mode=0o700)
        executable = root / "artesian-mcp"
        executable.symlink_to(binary)
        home = root / "home"
        home.mkdir(mode=0o700)
        env = {
            "HOME": str(home), "PATH": os.defpath, "FASTEMBED_CACHE_DIR": str(cache),
            "ARTESIAN_STATS_DIR": str(root / "stats"),
            "ARTESIAN_INFERENCE_RUNTIME_DIR": str(runtime), "ARTESIAN_EMBEDDER_IDLE_SECS": "12",
        }
        clients = []
        worker = None
        try:
            for group in range(2):
                memory = root / f"db-{group}" / "memory"
                memory.mkdir(parents=True)
                (memory / "index.md").write_text("cat dog mouse")
            for index in range(10 if shared else 1):
                proc = await asyncio.create_subprocess_exec(
                    executable, "--backend", "sqlite-vec",
                    "--root", str(root / f"db-{index % 2}"),
                    "--collection", f"collection-{index % 2}", "--project", f"project-{index}",
                    stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
                    cwd=root, env=env, limit=1 << 20,
                )
                client = Client(proc, index)
                clients.append(client)
                await client.setup()

            await asyncio.gather(*(client.store() for client in clients))
            await asyncio.gather(*(client.recall() for client in clients))
            if shared:
                worker = worker_pid(runtime, clients)
                assert model_children(clients) == [worker], "expected exactly one inference worker"
            sizes = [footprint(client.proc.pid) for client in clients]
            if shared and max(sizes) >= 10_000_000:
                raise RuntimeError(f"expected each stdio client below 10 MB after store/find, observed {sizes}")
            result = {
                "count": len(clients), "clients_bytes": sizes,
                "worker_bytes": footprint(worker) if worker else 0,
            }
            result["total_bytes"] = sum(sizes) + result["worker_bytes"]

            contexts = await asyncio.gather(*(
                client.tool("memory.context", {"query": "Shared marker", "index_chars": 3})
                for client in clients
            ))
            assert all(context["index"] == "cat" for context in contexts)
            result["after_context_clients_bytes"] = [footprint(client.proc.pid) for client in clients]
            entries = [json.loads(line) for line in (root / "stats/token_savings.jsonl").read_text().splitlines()]
            # The pinned cl100k tokenizer returns 15 per fixture and 3/1 for the full/short index.
            for op, expected in (("memory.find", (15, 15)), ("memory.context", (18, 16))):
                records = [entry for entry in entries if entry["op"] == op]
                assert len(records) == len(clients)
                assert all((entry["baseline_tokens"], entry["returned_tokens"]) == expected for entry in records)

            if shared:
                old = worker
                assert worker_pid(runtime, clients) == old
                os.kill(old, signal.SIGKILL)  # The test-owned socket and parent check identify this worker.
                await wait_gone(old, 10)
                worker = None
                await asyncio.gather(*(client.recall() for client in clients))
                worker = worker_pid(runtime, clients)
                assert worker != old and model_children(clients) == [worker]
                result["recovered_after_kill"] = True

            await asyncio.gather(*(client.close() for client in clients))
            result["clients_exited_on_eof"] = True
            if shared:
                await wait_gone(worker, 30)
                assert not (runtime / "v1.sock").exists()
                worker = None
                result["worker_exited_idle"] = True
            return result
        finally:
            # Even a failed acceptance must release its processes before removing test files.
            if shared and any(client.proc.returncode is None for client in clients):
                try:
                    owned = worker_pid(runtime, clients)
                    os.kill(owned, signal.SIGTERM)
                    await wait_gone(owned, 10)
                except (FileNotFoundError, ConnectionRefusedError, ProcessLookupError):
                    pass
            for client in clients:
                if client.proc.returncode is None:
                    client.proc.terminate()
                    await client.proc.wait()


async def main():
    if not __debug__:
        raise RuntimeError("run this acceptance test without Python's -O flag")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    cache = args.cache.resolve(strict=True)
    results = {"metric": "physical footprint bytes" if platform.system() == "Darwin" else "PSS bytes"}
    if args.baseline:
        results["baseline"] = await run(args.baseline.resolve(strict=True), cache, shared=False)
    results["candidate"] = await run(args.binary.resolve(strict=True), cache, shared=True)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
