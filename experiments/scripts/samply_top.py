#!/usr/bin/env python3
"""Print top functions by self / inclusive time from a samply .json.gz.

samply records raw frame addresses; symbolication happens at view time
in the Firefox profiler UI. For text-mode summaries we instead read the
`<profile>.syms.json` sidecar that samply writes when invoked with
`--unstable-presymbolicate` (set by `profile.sh`), and resolve each
frame's (library, address) → symbol name ourselves.

Two tables are printed:

  --- top N by self time ---
    each frame counted only when it is the LEAF of the stack at sample
    time. Self-time hotspots are where work actually happens.

  --- top N by inclusive time ---
    each frame counted whenever it appears ANYWHERE in the stack.
    Inclusive-time hotspots show which call paths dominate.

Usage: samply_top.py <profile.json.gz> [-n N] [--filter SUBSTRING]
"""
import argparse
import bisect
import gzip
import json
import os
import sys
from collections import Counter


def load_sidecar(profile_path):
    """Return {lib_name: sorted [(rva, size, symbol_name), ...]} or None."""
    candidates = [
        profile_path + ".syms.json",
        profile_path.replace(".json.gz", ".syms.json"),
        profile_path.replace(".json.gz", ".json.syms.json"),
    ]
    for path in candidates:
        if os.path.exists(path):
            break
    else:
        return None

    with open(path) as fh:
        sc = json.load(fh)

    string_table = sc["string_table"]
    by_lib = {}
    for entry in sc["data"]:
        name = entry["debug_name"]
        table = []
        for sym in entry.get("symbol_table", []):
            sym_name = string_table[sym["symbol"]]
            table.append((sym["rva"], sym["size"], sym_name))
        table.sort(key=lambda x: x[0])
        by_lib[name] = table
    return by_lib


def symbolicate(by_lib, lib_name, addr):
    table = by_lib.get(lib_name)
    if not table:
        return None
    rvas = [t[0] for t in table]
    i = bisect.bisect_right(rvas, addr) - 1
    if i < 0:
        return None
    rva, size, sym = table[i]
    if rva <= addr < rva + size:
        return sym
    return None


def demangle_short(name):
    """Trim trailing rust hash and collapse very long generic spellings."""
    if name is None:
        return None
    # Strip Rust legacy mangling hash suffix `::h<16hex>` if present (already
    # demangled output usually keeps it).
    import re
    name = re.sub(r"::h[0-9a-f]{16}\b", "", name)
    return name


def build_frame_resolver(thread, by_lib):
    """Return a function frame_idx -> symbol_name."""
    strings = thread["stringArray"]
    res_lib = thread["resourceTable"].get("lib", [])
    res_name = thread["resourceTable"]["name"]
    func_resource = thread["funcTable"]["resource"]
    func_name = thread["funcTable"]["name"]
    frame_func = thread["frameTable"]["func"]
    frame_addr = thread["frameTable"]["address"]

    def resolve(frame_idx):
        func_idx = frame_func[frame_idx]
        resource_idx = func_resource[func_idx]
        if resource_idx is None or resource_idx < 0:
            return strings[func_name[func_idx]]
        lib_name = strings[res_name[resource_idx]]
        addr = frame_addr[frame_idx]
        if addr is None or addr < 0 or by_lib is None:
            return f"{lib_name}!{strings[func_name[func_idx]]}"
        sym = symbolicate(by_lib, lib_name, addr)
        if sym:
            return demangle_short(sym)
        return f"{lib_name}!{strings[func_name[func_idx]]}"

    return resolve


def aggregate(profile, by_lib):
    self_time = Counter()
    incl_time = Counter()
    total = 0

    for thread in profile["threads"]:
        resolve = build_frame_resolver(thread, by_lib)
        stacks = thread["stackTable"]
        stack_prefix = stacks["prefix"]
        stack_frame = stacks["frame"]
        sample_stacks = thread["samples"]["stack"]

        for stk in sample_stacks:
            if stk is None:
                continue
            total += 1

            leaf_name = resolve(stack_frame[stk])
            self_time[leaf_name] += 1

            seen = set()
            walk = stk
            while walk is not None:
                name = resolve(stack_frame[walk])
                if name not in seen:
                    incl_time[name] += 1
                    seen.add(name)
                walk = stack_prefix[walk]
    return self_time, incl_time, total


def shorten(name, width=110):
    if name is None:
        return "<unresolved>"
    if len(name) <= width:
        return name
    return name[: width - 3] + "..."


def print_table(title, counter, total, n, name_filter):
    print(f"\n--- {title} ---")
    rows = counter.most_common()
    if name_filter:
        rows = [(n, c) for n, c in rows if name_filter in (n or "")]
    for name, c in rows[:n]:
        print(f"  {100 * c / total:5.1f}%  {shorten(name)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("profile", help="path to samply .json.gz")
    ap.add_argument("-n", "--top", type=int, default=25)
    ap.add_argument(
        "--filter",
        default=None,
        help="only show frames whose resolved name contains this substring",
    )
    args = ap.parse_args()

    by_lib = load_sidecar(args.profile)
    if by_lib is None:
        print(
            "[warn] no .syms.json sidecar found next to profile; frames will be "
            "raw addresses. Re-record with `profile.sh` (it sets "
            "--unstable-presymbolicate).",
            file=sys.stderr,
        )

    with gzip.open(args.profile, "rt") as fh:
        prof = json.load(fh)

    self_t, incl_t, total = aggregate(prof, by_lib)
    if total == 0:
        sys.exit("no samples in profile")

    print(f"profile: {args.profile}")
    print(f"total samples: {total}")

    print_table(f"top {args.top} by self time", self_t, total, args.top, args.filter)
    print_table(f"top {args.top} by inclusive time", incl_t, total, args.top, args.filter)


if __name__ == "__main__":
    main()
