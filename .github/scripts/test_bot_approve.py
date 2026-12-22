# SPDX-License-Identifier: Apache-2.0

import json
import os
import subprocess
import tempfile
import textwrap
import unittest
from pathlib import Path


GH = """#!/usr/bin/env python3
import json, os, sys
from pathlib import Path

args = sys.argv[1:]
if args[:2] == ['pr', 'view']:
    print(json.dumps({'state':'OPEN', 'baseRefName':'main', 'author':{'login':'fixture'},
                      'reviewDecision':'REVIEW_REQUIRED', 'headRefOid':'b'*40}))
elif args[:2] == ['api', 'repos/fixture/repository/git/ref/heads/main']:
    print('a'*40)
elif args[0] == 'api' and ('repos/fixture/repository/compare/' + 'a'*40 + '...' + 'b'*40) in args:
    requests = Path(os.environ['COMPARE_CALLS'])
    previous = requests.read_text() if requests.exists() else ''
    requests.write_text(previous + 'GET\\n')
    status = json.loads(os.environ['COMPARE_STATUSES'])[len(previous.splitlines())]
    if '--include' in args and status != 'no-response':
        code = 200 if status == 'missing' else status
        sys.stdout.write(f'HTTP/2.0 {code} Fixture\\r\\nContent-Type: application/json\\r\\n\\r\\n')
    if status == 'missing':
        print('null' if args[-1] == '.behind_by' else '{}')
    elif status != 200:
        print('gh: transport disconnected' if status == 'no-response' else f'gh: HTTP {status}: GitHub API error', file=sys.stderr)
        sys.exit(1)
    else:
        print('gh: compare response warning', file=sys.stderr)
        print(2 if args[-1] == '.behind_by' else '{"behind_by":2}')
else:
    sys.exit('unexpected API call')
"""


class BotApproveTest(unittest.TestCase):
    def resolve(self, statuses):
        workflow = Path(__file__).parent.parent / "workflows" / "bot-approve.yml"
        step = workflow.read_text().split("- name: Resolve PR context\n", 1)[1]
        step = step.split("\n            - name: ", 1)[0].split("run: |\n", 1)[1]
        script = textwrap.dedent(step).replace("${{ github.repository }}", "fixture/repository")
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for name, body in [("gh", GH), ("sleep", "#!/bin/sh\nexit 0\n")]:
                path = root / name
                path.write_text(body)
                path.chmod(0o700)
            event = root / "event.json"
            event.write_text('{"workflow_run":{"pull_requests":[{"number":17}]}}')
            output = root / "output"
            output.touch()
            calls = root / "compare-calls"
            completed = subprocess.run(
                ["bash", "-eo", "pipefail", "-c", script],
                capture_output=True,
                text=True,
                timeout=10,
                env={
                    "PATH": f"{root}{os.pathsep}{os.environ['PATH']}",
                    "GITHUB_REPOSITORY": "fixture/repository",
                    "GITHUB_EVENT_PATH": str(event),
                    "GITHUB_OUTPUT": str(output),
                    "COMPARE_CALLS": str(calls),
                    "COMPARE_STATUSES": json.dumps(statuses),
                },
            )
            return completed, calls.read_text().count("GET"), output.read_text()

    def test_compare_retries_only_transient_not_found(self):
        completed, calls, output = self.resolve([404, 200])
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(calls, 2)
        self.assertIn("behind_by=2\n", output)
        self.assertIn("is_behind=true\n", output)

    def test_compare_failure_leaves_approval_context_empty(self):
        for statuses in [[404, 404, 404], [403], ["missing"], ["no-response"]]:
            with self.subTest(statuses=statuses):
                completed, calls, output = self.resolve(statuses)
                self.assertNotEqual(completed.returncode, 0)
                self.assertEqual(calls, len(statuses))
                self.assertIn("GitHub compare", completed.stderr)
                self.assertEqual(output, "")

    def run_sync(self, gh_body):
        workflow = Path(__file__).parent.parent / "workflows" / "bot-approve.yml"
        step = workflow.read_text().split("- name: Sync PR branch with main when behind\n", 1)[1]
        step = step.split("\n            - name: ", 1)[0].split("run: |\n", 1)[1]
        script = textwrap.dedent(step).replace("${{ github.repository }}", "fixture/repository")
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            gh = root / "gh"
            gh.write_text(gh_body)
            gh.chmod(0o700)
            summary = root / "summary.md"
            summary.touch()
            completed = subprocess.run(
                ["bash", "-eo", "pipefail", "-c", script],
                capture_output=True,
                text=True,
                timeout=10,
                env={
                    "PATH": f"{root}{os.pathsep}{os.environ['PATH']}",
                    "BOT_TOKEN": "",
                    "GH_FALLBACK_TOKEN": "fallback-token",
                    "PR_NUMBER": "89",
                    "PR_HEAD_SHA": "c" * 40,
                    "GITHUB_STEP_SUMMARY": str(summary),
                },
            )
            return completed, summary.read_text()

    def test_sync_403_workflow_scope_emits_maintainer_handoff(self):
        gh_403 = """#!/usr/bin/env python3
import sys
print("gh: refusing to allow a GitHub App to create or update workflow without `workflow` permission (HTTP 403)", file=sys.stderr)
sys.exit(1)
"""
        completed, summary = self.run_sync(gh_403)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        expected_cmd = (
            "gh api repos/fixture/repository/pulls/89/update-branch -X PUT -f expected_head_sha="
            + "c" * 40
        )
        self.assertIn("Maintainer handoff command:", completed.stdout)
        self.assertIn(expected_cmd, completed.stdout)
        self.assertIn(expected_cmd, summary)

    def test_sync_non_403_error_still_fails(self):
        gh_500 = """#!/usr/bin/env python3
import sys
print("gh: HTTP 500: Internal Server Error", file=sys.stderr)
sys.exit(1)
"""
        completed, summary = self.run_sync(gh_500)
        self.assertNotEqual(completed.returncode, 0)
        self.assertEqual(summary, "")

    def test_sync_unrelated_403_rate_limit_still_fails(self):
        for msg in [
            "gh: API rate limit exceeded (HTTP 403)",
            "gh: 403 Forbidden: Resource not accessible by integration",
            "gh: branch protection denied update-branch (HTTP 403)",
        ]:
            with self.subTest(msg=msg):
                gh_403 = f"""#!/usr/bin/env python3
import sys
print({msg!r}, file=sys.stderr)
sys.exit(1)
"""
                completed, summary = self.run_sync(gh_403)
                self.assertNotEqual(completed.returncode, 0)
                self.assertEqual(summary, "")


if __name__ == "__main__":
    unittest.main()
