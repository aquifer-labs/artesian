# SPDX-License-Identifier: Apache-2.0
"""Check for a filled verification section in the pull request description."""

import json
import os
import re
from pathlib import Path


def has_verification(body):
    r"""Recognize the template heading and evidence, including command output.

    >>> has_verification("## How it was verified\n<!-- template -->\n## Review\nlooks good")
    False
    >>> has_verification("## How it was verified\n```sh\njust ci # passed\n```")
    True
    >>> has_verification("```md\n## How it was verified\nexample\n```")
    False
    >>> has_verification("## What and why\r\nFix.\r\n## How it was verified\r\n4 tests passed.")
    True
    """
    in_section = False
    fence = None
    for line in re.sub(r"<!--.*?(?:-->|\Z)", "", body, flags=re.DOTALL).splitlines():
        line = line.strip()
        if fence:
            if line.startswith(fence) and not line.strip(fence[0]):
                fence = None
            elif in_section and line:
                return True
        elif match := re.match(r"`{3,}|~{3,}", line):
            fence = match[0]
        elif match := re.fullmatch(r"#{1,2}\s+(.+)", line):
            in_section = match[1].casefold() == "how it was verified"
        elif in_section and line and not line.startswith("#"):
            return True
    return False


if __name__ == "__main__":
    event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text(encoding="utf-8"))
    if not has_verification(event["pull_request"].get("body") or ""):
        raise SystemExit("Fill in 'How it was verified' with the checks you ran and their results.")
