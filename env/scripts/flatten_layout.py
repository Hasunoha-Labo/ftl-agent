"""Flatten `gdb ptype /o` output into lines: offset size path type.  Usage: flatten_layout.py CommandGui [max_depth]"""

import re
import sys
from pathlib import Path

name = sys.argv[1]
max_depth = int(sys.argv[2]) if len(sys.argv) > 2 else 2
lines = Path(__file__).resolve().parents[1].joinpath("build/layout", name + ".txt").read_text().splitlines()
stack = []  # (offset, size, type) of open aggregates
head = re.compile(r"^/\*\s+(\d+)(?::\s*\d+)?\s+\|\s+(\d+) \*/\s+(.*)$")
for line in lines[1:]:
    m = head.match(line)
    if m:
        offset, size, rest = int(m.group(1)), int(m.group(2)), m.group(3).strip()
        if rest.endswith("{"):
            stack.append((offset, size, rest[:-1].strip()))
        elif len(stack) <= max_depth:
            print(f"{offset:6d} {size:5d} {'.'.join(['?'] * len(stack))}{'.' if stack else ''}{rest}")
        continue
    m = re.match(r"^\s+}\s*([\w\[\]\*]*);", line)
    if m and stack:
        offset, size, kind = stack.pop()
        if len(stack) <= max_depth:
            print(f"{offset:6d} {size:5d} {'  ' * len(stack)}<{kind}> {m.group(1)}")
