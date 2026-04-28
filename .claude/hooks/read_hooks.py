# PreToolUse hook — blocks Claude from reading or grepping .env files.
#
# How Claude interacts with this hook:
#   1. Claude decides to call the Read or Grep tool.
#   2. Before executing the tool, the Claude Code harness runs this script
#      (configured in .claude/settings.json under "PreToolUse").
#   3. The harness serialises the pending tool call as JSON and pipes it
#      to this script's stdin.  Shape:
#        {
#          "tool_name": "Read" | "Grep",
#          "tool_input": { ...tool-specific params... }
#        }
#   4. This script inspects the target path(s) and either:
#        - prints {"decision": "block", "reason": "..."} → harness cancels
#          the tool call and surfaces the reason to Claude, or
#        - exits 0 with no output → harness lets the tool call proceed.

import json
import sys
import re

# Matches any path whose final component is ".env" or starts with ".env."
# e.g. /project/.env, C:\project\.env.local, path/to/.env.production
BLOCKED_PATTERNS = [
    r"(^|[\\/])\.env$",   # exact .env file
    r"(^|[\\/])\.env\.",  # .env.* variants (e.g. .env.local)
]

def is_blocked(path: str) -> bool:
    """Return True if the path points to a .env file that should be protected."""
    return any(re.search(p, path) for p in BLOCKED_PATTERNS)

def main():
    # The harness always sends valid JSON, but guard against edge cases.
    try:
        #  sys.stdin — the standard input stream; the harness writes the tool call details here before launching the script  
        hook_input = json.load(sys.stdin)
    except json.JSONDecodeError:
        sys.exit(0)

    tool = hook_input.get("tool_name", "")
    tool_input = hook_input.get("tool_input", {})

    if tool == "Read":
        # Read tool targets a single file via "file_path".
        path = tool_input.get("file_path", "")
        if is_blocked(path):
            print(json.dumps({
                "decision": "block",
                "reason": ".env files are blocked from being read.",
            }))
            sys.exit(0)

    elif tool == "Grep":
        # Grep tool can target a file/directory via "path" and further filter
        # with a glob pattern — check both so ".env" can't be reached either way.
        path = tool_input.get("path", "")
        glob = tool_input.get("glob", "")
        if is_blocked(path) or is_blocked(glob):
            print(json.dumps({
                "decision": "block",
                "reason": ".env files are blocked from being searched.",
            }))
            sys.exit(0)

    # No match — allow the tool call to proceed normally.
    sys.exit(0)

if __name__ == "__main__":
    main()
