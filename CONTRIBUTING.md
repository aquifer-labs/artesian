<!-- SPDX-License-Identifier: Apache-2.0 -->

# Contributing

These guidelines apply to contributors and to agents working on their behalf.

## Start with one issue

- Check open issues, linked pull requests and the current `main` branch. A report against an older release can describe a fix that has already shipped. In that case, identify the fixing commit or release and verify the original scenario.
- For a bug, give the version, platform, affected interface or backend, minimal steps, expected result and observed result. Use synthetic data, temporary directories and disposable test collections. Remove secrets and private memory from examples.
- For a feature, describe the user problem and an observable acceptance criterion. Ask the maintainer when competing behaviors would change the public contract.

## Fix and verify the behavior

Reproduce the issue or first write a regression test that fails for the reported reason. Fix the cause and run the same check again. Exercise the entry point the reporter used. Check other callers that share the changed code, including old records, retries or concurrent use when the change affects them.

Use the [development guide](docs/development.md) to choose targeted checks. Run `just ci` before submitting. If a check needs an unavailable service or platform, record the skipped check and the environment it needs. For a performance claim, compare the same workload before and after and verify that the result still matches.

## Submit a pull request

Keep each pull request focused on one problem. Give it a short title such as `fix(aquifer): preserve access counts on retry`. Use `Closes #123` when the entire issue is resolved. For a partial fix, link the issue and name the outstanding behavior.

Fill in **How it was verified** in the [PR template](.github/pull_request_template.md). Include the commands actually run, their results and any relevant skips. Give a short redacted CLI transcript, MCP result, backend assertion or TUI capture when it shows the user-visible change. The PR description check flags empty verification sections and runs again after edits. Reviewers assess the evidence itself. Keep unrelated refactors in a separate PR. Recheck affected behavior after addressing review feedback and check CI on the latest revision.

Artesian uses the Developer Certificate of Origin. Sign off every commit with `git commit -s` to certify that you have the right to submit the contribution under Apache-2.0.
