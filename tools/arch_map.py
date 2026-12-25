#!/usr/bin/env python3
"""Live Architecture Map, Blast-Radius Query, Big-File Outline & Contract Guard.

100% Python stdlib — zero third-party dependencies.

Usage:
  python tools/arch_map.py impact <file> [<file2> ...]
  python tools/arch_map.py impact --git-diff
  python tools/arch_map.py outline <file> [--min-fn-lines 60]
  python tools/arch_map.py generate-doc [--out docs/ARCHITECTURE.md]
  python tools/arch_map.py check [--strict-doc]
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
CONTRACTS_PATH = REPO_ROOT / "tools" / "architecture_contracts.json"
DEFAULT_DOC_PATH = REPO_ROOT / "docs" / "ARCHITECTURE.md"

RUST_CRATE_ROOTS: Dict[str, Path] = {
    "app": REPO_ROOT / "src",
    "rosh-core": REPO_ROOT / "crates" / "rosh-core" / "src",
    "replay-audit": REPO_ROOT / "tools" / "replay_audit" / "src",
}

RE_MOD_TEST_START = re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?mod\s+\w*test\w*\s*\{")
RE_ATTR_CFG_TEST = re.compile(r"^\s*#\[cfg\(test\)\]\s*$")
RE_CRATE_USE = re.compile(r"\bcrate::([a-z0-9_]+)\b")
RE_CORE_USE = re.compile(r"\brosh_core::([a-z0-9_]+)\b")
RE_REEXPORT_CORE = re.compile(r"^\s*pub\s+use\s+rosh_core::([a-z0-9_]+)(?:::|\s*;)")
RE_ITEM_DECL = re.compile(
    r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?"
    r"(?:(struct|enum|trait|fn|impl)\s+([A-Za-z_][A-Za-z0-9_<>:,\s]*))"
)
RE_SECTION_BANNER = re.compile(r"^\s*//\s*={4,}\s*$")
RE_COMMENT_TITLE = re.compile(r"^\s*//\s*(.+?)\s*$")
RE_IPC_KIND_BLOCK = re.compile(r"enum\s+IpcKind\s*\{(.*?)\}", re.DOTALL)
RE_HTML_IPC_TYPE = re.compile(r"""type\s*:\s*['"]([a-z0-9_]+)['"]""")
RE_MATCH_ID = re.compile(r"\b916\d{7}\b")


def norm_rel(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return path.as_posix().replace("\\", "/")


def camel_to_snake(name: str) -> str:
    s1 = re.sub(r"(.)([A-Z][a-z]+)", r"\1_\2", name)
    return re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s1).lower()


def is_external_test_file(rel: str) -> bool:
    name = Path(rel).name
    return name.endswith("_tests.rs") or name == "integration_tests.rs"


@dataclass
class ModuleInfo:
    rel_path: str
    crate: str
    mod_name: str
    total_lines: int
    prod_lines: int
    test_lines: int
    is_test_only: bool
    prod_deps: Set[str]
    test_deps: Set[str]


def split_prod_and_test_lines(lines: List[str], is_test_only: bool) -> Tuple[List[str], List[str]]:
    if is_test_only:
        return [], lines
    mod_test_idx: Optional[int] = None
    for idx, line in enumerate(lines):
        if RE_MOD_TEST_START.match(line):
            mod_test_idx = idx - 1 if idx > 0 and RE_ATTR_CFG_TEST.match(lines[idx - 1]) else idx
            break
    if mod_test_idx is None:
        return lines, []
    return lines[:mod_test_idx], lines[mod_test_idx:]


def strip_line_comments(lines: Iterable[str]) -> str:
    out: List[str] = []
    for line in lines:
        s = line.lstrip()
        if s.startswith("//"):
            continue
        out.append(line)
    return "\n".join(out)


def scan_rust_workspace() -> Tuple[Dict[str, ModuleInfo], Dict[str, str]]:
    """Scan Rust modules and resolve both intra-crate and cross-crate dependencies."""
    crate_mod_to_path: Dict[Tuple[str, str], str] = {}
    all_files: List[Tuple[str, Path]] = []

    for crate_name, root_dir in RUST_CRATE_ROOTS.items():
        if not root_dir.exists():
            continue
        for p in sorted(root_dir.glob("*.rs")):
            rel = norm_rel(p)
            crate_mod_to_path[(crate_name, p.stem)] = rel
            all_files.append((crate_name, p))

    # Detect `pub use rosh_core::<mod>` re-exports in src/main.rs so `crate::tactical_engine`
    # inside src/ resolves accurately to crates/rosh-core/src/tactical_engine.rs.
    app_reexports_to_core: Dict[str, str] = {}
    main_rs = REPO_ROOT / "src" / "main.rs"
    if main_rs.exists():
        for line in main_rs.read_text(encoding="utf-8", errors="replace").splitlines():
            m = RE_REEXPORT_CORE.match(line)
            if m:
                core_mod = m.group(1)
                core_target = crate_mod_to_path.get(("rosh-core", core_mod))
                if core_target:
                    app_reexports_to_core[core_mod] = core_target

    # Also detect `pub use rosh_core::X::*;` wrapper modules in src/ (e.g. map_data, enemy_items)
    src_core_wrappers: Dict[str, str] = {}
    for mod_name in ("map_data", "enemy_items"):
        wrapper = REPO_ROOT / "src" / f"{mod_name}.rs"
        core_target = crate_mod_to_path.get(("rosh-core", mod_name))
        if wrapper.exists() and core_target:
            txt = wrapper.read_text(encoding="utf-8", errors="replace")
            if f"pub use rosh_core::{mod_name}::*" in txt:
                src_core_wrappers[norm_rel(wrapper)] = core_target

    modules: Dict[str, ModuleInfo] = {}

    def resolve_refs(crate_name: str, self_rel: str, self_mod: str, text: str) -> Set[str]:
        deps: Set[str] = set()
        for target_mod in set(RE_CRATE_USE.findall(text)):
            if target_mod == self_mod:
                continue
            if crate_name == "app" and target_mod in app_reexports_to_core:
                deps.add(app_reexports_to_core[target_mod])
            elif (crate_name, target_mod) in crate_mod_to_path:
                target_rel = crate_mod_to_path[(crate_name, target_mod)]
                if target_rel != self_rel:
                    deps.add(target_rel)
        for core_mod in set(RE_CORE_USE.findall(text)):
            target_rel = crate_mod_to_path.get(("rosh-core", core_mod))
            if target_rel and target_rel != self_rel:
                deps.add(target_rel)
        # Handle `src/ipc_handlers.rs` (`use super::*;` in main.rs)
        if self_rel == "src/ipc_handlers.rs" and "use super::*;" in text:
            deps.add("src/main.rs")
        # Wrapper modules directly depend on their rosh-core counterpart
        if self_rel in src_core_wrappers:
            deps.add(src_core_wrappers[self_rel])
        return deps

    for crate_name, p in all_files:
        rel = norm_rel(p)
        lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
        test_only = is_external_test_file(rel)
        prod_lines, test_lines = split_prod_and_test_lines(lines, test_only)

        # Handle `src/main.rs` which declares `mod foo;` and calls top-level items via `use foo::...`
        prod_text = strip_line_comments(prod_lines)
        test_text = strip_line_comments(test_lines)

        prod_deps = resolve_refs(crate_name, rel, p.stem, prod_text)
        test_deps = resolve_refs(crate_name, rel, p.stem, test_text)

        # In crate roots (main.rs / lib.rs), `use foo::...` without `crate::` also indicates direct dep.
        if p.stem in ("main", "lib"):
            for m in re.finditer(r"^\s*(?:pub\s+)?use\s+([a-z0-9_]+)::", prod_text, re.MULTILINE):
                target_mod = m.group(1)
                if crate_name == "app" and target_mod in app_reexports_to_core:
                    prod_deps.add(app_reexports_to_core[target_mod])
                elif (crate_name, target_mod) in crate_mod_to_path:
                    t = crate_mod_to_path[(crate_name, target_mod)]
                    if t != rel:
                        prod_deps.add(t)

        modules[rel] = ModuleInfo(
            rel_path=rel,
            crate=crate_name,
            mod_name=p.stem,
            total_lines=len(lines),
            prod_lines=len(prod_lines),
            test_lines=len(test_lines),
            is_test_only=test_only,
            prod_deps=prod_deps,
            test_deps=test_deps - prod_deps,
        )

    return modules, app_reexports_to_core


def find_prod_sccs(modules: Dict[str, ModuleInfo]) -> List[List[str]]:
    """Find strongly connected components of size >= 2 in production dependency graph."""
    prod_nodes = [m for m, info in modules.items() if not info.is_test_only]
    adj: Dict[str, List[str]] = {
        m: sorted(d for d in modules[m].prod_deps if d in modules and not modules[d].is_test_only)
        for m in prod_nodes
    }

    index_counter = [0]
    stack: List[str] = []
    on_stack: Set[str] = set()
    indices: Dict[str, int] = {}
    lowlink: Dict[str, int] = {}
    sccs: List[List[str]] = []

    def strongconnect(v: str) -> None:
        indices[v] = index_counter[0]
        lowlink[v] = index_counter[0]
        index_counter[0] += 1
        stack.append(v)
        on_stack.add(v)

        for w in adj.get(v, []):
            if w not in indices:
                strongconnect(w)
                lowlink[v] = min(lowlink[v], lowlink[w])
            elif w in on_stack:
                lowlink[v] = min(lowlink[v], indices[w])

        if lowlink[v] == indices[v]:
            comp: List[str] = []
            while True:
                w = stack.pop()
                on_stack.remove(w)
                comp.append(w)
                if w == v:
                    break
            if len(comp) >= 2:
                sccs.append(sorted(comp))

    for v in sorted(prod_nodes):
        if v not in indices:
            strongconnect(v)

    return sorted(sccs)


def load_contracts() -> dict:
    if not CONTRACTS_PATH.exists():
        raise FileNotFoundError(f"Missing contracts file: {CONTRACTS_PATH}")
    return json.loads(CONTRACTS_PATH.read_text(encoding="utf-8"))


def build_reverse_graph(modules: Dict[str, ModuleInfo]) -> Tuple[Dict[str, Set[str]], Dict[str, Set[str]]]:
    rev_prod: Dict[str, Set[str]] = defaultdict(set)
    rev_test: Dict[str, Set[str]] = defaultdict(set)
    for mod, info in modules.items():
        if info.is_test_only:
            for d in info.prod_deps | info.test_deps:
                rev_test[d].add(mod)
        else:
            for d in info.prod_deps:
                rev_prod[d].add(mod)
            for d in info.test_deps:
                rev_test[d].add(mod)
    return rev_prod, rev_test


def bfs_transitive(start: Iterable[str], graph: Dict[str, Set[str]]) -> Dict[str, int]:
    dist: Dict[str, int] = {}
    q: deque[Tuple[str, int]] = deque()
    seed = set(start)
    for s in sorted(seed):
        for nxt in sorted(graph.get(s, ())):
            if nxt not in seed and nxt not in dist:
                dist[nxt] = 1
                q.append((nxt, 1))
    while q:
        cur, d = q.popleft()
        for nxt in sorted(graph.get(cur, ())):
            if nxt not in seed and nxt not in dist:
                dist[nxt] = d + 1
                q.append((nxt, d + 1))
    return dist


def lookup_layer(rel_path: str, contracts: dict) -> Tuple[str, dict]:
    for layer_id, layer in contracts["layers"].items():
        if rel_path in layer["modules"]:
            return layer_id, layer
    if rel_path.startswith("crates/rosh-core/"):
        return "L2_core_decision", contracts["layers"]["L2_core_decision"]
    if rel_path.startswith("tools/"):
        return "OFFLINE_audit_ml", contracts["layers"]["OFFLINE_audit_ml"]
    if rel_path.startswith("assets/"):
        return "L3C_overlay_ui", contracts["layers"]["L3C_overlay_ui"]
    return "UNCLASSIFIED", {"title": "Unclassified", "verify": ["cargo test --workspace --locked"]}


def cmd_impact(targets: List[str], use_git_diff: bool) -> int:
    contracts = load_contracts()
    modules, _ = scan_rust_workspace()
    rev_prod, rev_test = build_reverse_graph(modules)

    resolved: List[str] = []
    if use_git_diff:
        proc = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        for line in proc.stdout.splitlines():
            if len(line) >= 4:
                p = line[3:].strip().strip('"').replace("\\", "/")
                if " -> " in p:
                    p = p.split(" -> ", 1)[1]
                resolved.append(p)
        if not resolved:
            print("No modified files in git working tree.")
            return 0
    else:
        for raw in targets:
            p = Path(raw)
            if not p.is_absolute():
                p = REPO_ROOT / p
            rel = norm_rel(p)
            resolved.append(rel)

    print(f"=== BLAST RADIUS REPORT ({len(resolved)} target(s)) ===")
    verify_cmds: List[str] = []

    def add_verify(cmd: str) -> None:
        if cmd not in verify_cmds:
            verify_cmds.append(cmd)

    # Summarize targets
    print("\n[Targets]")
    for rel in resolved:
        layer_id, layer = lookup_layer(rel, contracts)
        info = modules.get(rel)
        if info:
            print(
                f"  - {rel}  ({layer_id}, prod={info.prod_lines}L, test={info.test_lines}L)"
            )
        else:
            exists = (REPO_ROOT / rel).exists()
            tag = "non-Rust/asset" if exists else "NOT FOUND"
            print(f"  - {rel}  ({layer_id}, {tag})")
        for c in layer.get("verify", []):
            add_verify(c)

    # Direct upstream (Rust)
    upstream = sorted(
        {d for r in resolved if r in modules for d in modules[r].prod_deps if d not in resolved}
    )
    print(f"\n[Direct Upstream Dependencies ({len(upstream)})]")
    if upstream:
        for u in upstream:
            print(f"  <- {u}")
    else:
        print("  (none)")

    # Direct & transitive downstream (Rust prod)
    downstream_dist = bfs_transitive(resolved, rev_prod)
    direct_down = sorted(k for k, d in downstream_dist.items() if d == 1)
    indirect_down = sorted((d, k) for k, d in downstream_dist.items() if d > 1)
    test_down = sorted({t for r in resolved for t in rev_test.get(r, ()) if t not in resolved})

    print(f"\n[Direct Rust Downstream ({len(direct_down)})]")
    if direct_down:
        for d in direct_down:
            layer_id, _ = lookup_layer(d, contracts)
            print(f"  -> {d}  ({layer_id})")
    else:
        print("  (none — leaf module!)")

    print(f"\n[Transitive Rust Downstream ({len(indirect_down)})]")
    if indirect_down:
        for hop, d in indirect_down:
            layer_id, _ = lookup_layer(d, contracts)
            print(f"  --({hop} hops)--> {d}  ({layer_id})")
    else:
        print("  (none)")

    if test_down:
        print(f"\n[Test-Only Consumers ({len(test_down)})]")
        for t in test_down:
            print(f"  ~> {t}")

    # Cross-language silent contracts triggered:
    # Exclude top-level entrypoint shells (`src/main.rs`, `src/ipc_handlers.rs`) from transitive
    # contract propagation unless they are explicitly targeted, avoiding false IPC alarms on core edits.
    shell_roots = {"src/main.rs", "src/ipc_handlers.rs"}
    touched_scope = set(resolved) | {k for k in downstream_dist.keys() if k not in shell_roots}
    triggered = []
    for c in contracts["silent_contracts"]:
        prod_hits = sorted(set(c["producers"]) & touched_scope)
        art_hits = sorted(set(c["artifacts"]) & touched_scope)
        if prod_hits or art_hits:
            role = []
            if prod_hits:
                role.append(f"producer({len(prod_hits)})")
            if art_hits:
                role.append(f"artifact({len(art_hits)})")
            triggered.append((c, ", ".join(role)))
            for cmd in c.get("verify", []):
                add_verify(cmd)

    print(f"\n[Silent Cross-Language Contracts Triggered ({len(triggered)})]")
    if triggered:
        for c, role in triggered:
            print(f"  ! [{c['severity']}] {c['name']} ({c['id']}) — touched via {role}")
            print(f"    Risk: {c['retrain_risk']}")
            print(f"    Artifacts: {', '.join(c['artifacts'])}")
            other_consumers = [x for x in c["consumers"] if x not in resolved]
            if other_consumers:
                print(f"    Cross-boundary consumers: {', '.join(other_consumers[:8])}")
    else:
        print("  (none — isolated from non-compiler ML/IPC/cache contracts!)")

    print("\n[Recommended Verification Commands]")
    for cmd in verify_cmds:
        print(f"  $ {cmd}")

    return 0


def extract_file_outline(path: Path, min_fn_lines: int = 60) -> List[Tuple[int, int, str, str]]:
    """Extract major section headers, structs/enums, and long functions with exact line ranges."""
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    entries: List[Tuple[int, int, str, str]] = []
    if path.suffix != ".rs":
        # Lightweight Python / HTML outline
        for i, line in enumerate(lines, 1):
            if path.suffix == ".py" and re.match(r"^(class|def)\s+[A-Za-z0-9_]+", line):
                entries.append((i, i, "py", line.strip()[:72]))
            elif path.suffix == ".html" and re.match(r"^\s*function\s+[A-Za-z0-9_]+", line):
                entries.append((i, i, "js", line.strip()[:72]))
        return entries

    # Section banners: // ==== \n // Title \n // ====
    for i in range(len(lines) - 2):
        if RE_SECTION_BANNER.match(lines[i]) and RE_SECTION_BANNER.match(lines[i + 2]):
            m = RE_COMMENT_TITLE.match(lines[i + 1])
            if m:
                entries.append((i + 1, i + 3, "section", m.group(1)))

    # Brace-tracked top-level and impl-level items
    depth = 0
    fn_stack: List[Tuple[int, int, str, str]] = []
    for i, line in enumerate(lines, 1):
        stripped = line.lstrip()
        if RE_MOD_TEST_START.match(line) and depth == 0:
            entries.append((i, len(lines), "tests", stripped.split("{")[0].strip()))
            break
        if not stripped.startswith("//"):
            m = RE_ITEM_DECL.match(line)
            if m and depth <= 1:
                kind = m.group(1)
                sig = m.group(2).split("{")[0].split("(")[0].strip()
                if kind in ("struct", "enum", "trait") and depth == 0:
                    entries.append((i, i, kind, sig[:60]))
                elif kind == "fn":
                    fn_stack.append((i, depth, "fn", sig[:60]))
                elif kind == "impl" and depth == 0:
                    entries.append((i, i, "impl", sig[:60]))
            opens = line.count("{")
            closes = line.count("}")
            depth += opens - closes
            while fn_stack and depth <= fn_stack[-1][1] and (opens > 0 or closes > 0 or stripped.endswith(";")):
                start_l, _, kind, name = fn_stack.pop()
                span = i - start_l + 1
                if span >= min_fn_lines:
                    entries.append((start_l, i, f"fn ({span}L)", name))

    entries.sort(key=lambda x: (x[0], 0 if x[2] == "section" else 1))
    return entries


def cmd_outline(target: str, min_fn_lines: int) -> int:
    p = Path(target)
    if not p.is_absolute():
        p = REPO_ROOT / p
    if not p.exists():
        print(f"File not found: {target}", file=sys.stderr)
        return 1
    total = len(p.read_text(encoding="utf-8", errors="replace").splitlines())
    entries = extract_file_outline(p, min_fn_lines=min_fn_lines)
    print(f"=== OUTLINE: {norm_rel(p)} ({total} lines) ===")
    for start, end, kind, title in entries:
        rng = f"L{start}-L{end}" if end > start else f"L{start}"
        print(f"  {rng:<14} [{kind:<12}] {title}")
    return 0


def check_ipc_alignment() -> Tuple[List[str], int, int]:
    """Verify assets/hud.html and assets/calibration.html IPC `type` strings match Rust IpcKind."""
    errors: List[str] = []
    ipc_rs = REPO_ROOT / "src" / "ipc_handlers.rs"
    txt = ipc_rs.read_text(encoding="utf-8", errors="replace")
    m = RE_IPC_KIND_BLOCK.search(txt)
    if not m:
        return ["Could not locate `enum IpcKind` in src/ipc_handlers.rs"], 0, 0

    rust_types: Set[str] = set()
    for raw_line in m.group(1).splitlines():
        line = raw_line.strip()
        if not line or line.startswith("//") or line.startswith("#"):
            continue
        variant = line.split(",")[0].strip()
        if variant and variant != "Unknown":
            rust_types.add(camel_to_snake(variant))

    html_types: Set[str] = set()
    for html_rel in ("assets/hud.html", "assets/calibration.html"):
        hp = REPO_ROOT / html_rel
        htxt = hp.read_text(encoding="utf-8", errors="replace")
        found = set(RE_HTML_IPC_TYPE.findall(htxt))
        unknown = sorted(found - rust_types)
        if unknown:
            errors.append(f"{html_rel} sends IPC type(s) missing from Rust IpcKind: {unknown}")
        html_types |= found

    unused_rust = sorted(rust_types - html_types)
    if unused_rust:
        errors.append(f"Rust IpcKind has variant(s) never sent by HUD/Calibration HTML: {unused_rust}")

    return errors, len(rust_types), len(html_types)


def check_held_out_match_ids(contracts: dict) -> Tuple[List[str], int]:
    errors: List[str] = []
    splits_rel = contracts.get("held_out_splits_file", "benchmarks/splits_7.42a.json")
    splits_path = REPO_ROOT / splits_rel
    if not splits_path.exists():
        return [f"Single-source-of-truth splits file missing: {splits_rel}"], 0
    try:
        data = json.loads(splits_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return [f"Invalid JSON in {splits_rel}: {exc}"], 0
    expected_patch = contracts.get("patch", "7.42a")
    if data.get("patch") != expected_patch:
        errors.append(
            f"{splits_rel} patch mismatch: expected {expected_patch}, got {data.get('patch')}"
        )
    ids = data.get("pinned_held_out_match_ids")
    if not isinstance(ids, list) or not ids or not all(isinstance(x, int) for x in ids):
        errors.append(
            f"{splits_rel} must contain a non-empty integer list `pinned_held_out_match_ids`"
        )
        return errors, 0
    if len(set(ids)) != len(ids):
        errors.append(f"{splits_rel} contains duplicate match IDs in `pinned_held_out_match_ids`")
    for rel in contracts["held_out_match_id_sources"]:
        p = REPO_ROOT / rel
        if not p.exists():
            errors.append(f"Held-out match ID source missing: {rel}")
            continue
        txt = p.read_text(encoding="utf-8", errors="replace")
        if "splits_7.42a.json" not in txt:
            errors.append(f"{rel} does not reference splits_7.42a.json")
        hardcoded = sorted(set(RE_MATCH_ID.findall(txt)))
        if hardcoded:
            errors.append(
                f"{rel} still hardcodes match IDs instead of loading {splits_rel}: {hardcoded}"
            )
    return errors, len(ids)


def build_architecture_markdown(contracts: dict, modules: Dict[str, ModuleInfo]) -> str:
    rev_prod, _ = build_reverse_graph(modules)
    sccs = find_prod_sccs(modules)

    lines: List[str] = [
        "# R.O.S.H. Assistant — Live Architecture & Impact Reference (`7.42a`)",
        "",
        "> Auto-generated by `python tools/arch_map.py generate-doc`. Do not hand-edit; re-run after structural changes.",
        "",
        "## Quick Impact Lookup (Run Before Editing)",
        "",
        "```powershell",
        "# Check exact blast radius (Rust downstream + silent ML/IPC/cache contracts + test commands)",
        "python tools/arch_map.py impact crates/rosh-core/src/farm_planner.rs",
        "python tools/arch_map.py impact --git-diff",
        "",
        "# Jump straight to major sections/functions in a large file without reading the whole file",
        "python tools/arch_map.py outline src/tactical_overlay.rs",
        "",
        "# Verify zero new dependency cycles, IPC HTML<->Rust alignment, and held-out match ID parity",
        "python tools/arch_map.py check",
        "```",
        "",
        "## Layered Module Graph (Production Dependencies)",
        "",
        "```mermaid",
        "flowchart TD",
        "  subgraph L4[\"Layer 4: Desktop Runtime & Entry\"]",
        "    main[\"src/main.rs\"]",
        "    ipc[\"src/ipc_handlers.rs\"]",
        "    rt[\"src/tactical_runtime.rs\"]",
        "  end",
        "  subgraph L3[\"Layer 3: Feature Domains\"]",
        "    draft[\"Draft & Meta<br/>solver / builds / meta_snapshot / heroes\"]",
        "    vision[\"Vision & Capture<br/>capture / ocr / matcher / grid / minimap_nn / minimap_tracker\"]",
        "    overlay[\"Overlay & UI<br/>tactical_overlay + hud.html + calibration.html\"]",
        "  end",
        "  subgraph L2[\"Layer 2: Pure Decision Engine (rosh-core)\"]",
        "    core_facade[\"DecisionCore (lib.rs)\"]",
        "    engine[\"tactical_engine + fog_model + threat_tracker\"]",
        "    farm[\"farm_planner + farm_value_model + farm_graph + farm_state + lane_forecast + hero_farm_profile\"]",
        "  end",
        "  subgraph L1[\"Layer 1: Shared Types, Map & Infra\"]",
        "    core_base[\"rosh-core: contracts / types / map_data / vision / enemy_items\"]",
        "    infra[\"Desktop Infra: config / storage / diagnostics / vpk / map_data / gsi\"]",
        "  end",
        "  subgraph OFFLINE[\"Offline Audit & ML Pipelines\"]",
        "    audit[\"tools/replay_audit (ci-gate / eval-core / farm-eval)\"]",
        "    ml[\"tools/{fog_model, farm_model, minimap_ml, meta_snapshot}\"]",
        "  end",
        "  main --> ipc",
        "  main --> draft",
        "  main --> vision",
        "  main --> rt",
        "  rt --> vision",
        "  rt --> overlay",
        "  rt --> engine",
        "  rt --> farm",
        "  overlay --> engine",
        "  overlay --> farm",
        "  engine <--> farm",
        "  engine --> core_base",
        "  farm --> core_base",
        "  core_facade --> engine",
        "  core_facade --> farm",
        "  draft --> infra",
        "  vision --> infra",
        "  audit --> engine",
        "  audit --> farm",
        "  ml -.->|assets JSON/ONNX| engine",
        "  ml -.->|assets JSON/ONNX| farm",
        "  ml -.->|assets ONNX| vision",
        "```",
        "",
        f"### Tracked Production Dependency Cycles / SCCs ({len(sccs)} group(s) — Zero Expansion Allowed)",
        "",
    ]

    for idx, comp in enumerate(sccs, 1):
        lines.append(f"{idx}. **({len(comp)} modules)**: " + ", ".join(f"`{m}`" for m in comp))

    lines += [
        "",
        "## 6 Silent Cross-Language Contracts (Compiler Cannot Catch These)",
        "",
        "| Contract | Severity | Artifacts | Primary Risk |",
        "| :--- | :---: | :--- | :--- |",
    ]
    for c in contracts["silent_contracts"]:
        arts = ", ".join(f"`{a}`" for a in c["artifacts"])
        lines.append(f"| **{c['name']}** (`{c['id']}`) | `{c['severity']}` | {arts} | {c['retrain_risk']} |")

    lines += [
        "",
        "## Rust Production Modules & Fan-In Table",
        "",
        "| Layer | Module | Prod Lines | Test Lines | Fan-In | Direct Upstream Deps |",
        "| :--- | :--- | ---: | ---: | ---: | :--- |",
    ]

    prod_mods = [m for m in modules.values() if not m.is_test_only]
    layer_rank = {lid: ldata["rank"] for lid, ldata in contracts["layers"].items()}
    prod_mods.sort(
        key=lambda m: (
            layer_rank.get(lookup_layer(m.rel_path, contracts)[0], 99),
            -len(rev_prod.get(m.rel_path, ())),
            -m.prod_lines,
            m.rel_path,
        )
    )
    for m in prod_mods:
        lid, _ = lookup_layer(m.rel_path, contracts)
        fi = len(rev_prod.get(m.rel_path, ()))
        ups = ", ".join(f"`{Path(d).stem}`" for d in sorted(m.prod_deps)[:6])
        if len(m.prod_deps) > 6:
            ups += f" (+{len(m.prod_deps) - 6})"
        lines.append(
            f"| `{lid}` | `{m.rel_path}` | {m.prod_lines} | {m.test_lines} | {fi} | {ups or '—'} |"
        )

    lines += [
        "",
        "## Large-File Section Index (> 1,500 Prod Lines)",
        "",
        "Use `read_file(StartLine, EndLine)` with these line ranges instead of reading whole monoliths:",
        "",
    ]
    big_mods = sorted(
        [m for m in prod_mods if m.prod_lines >= 1500],
        key=lambda m: -m.prod_lines,
    )
    for m in big_mods:
        lines.append(f"### `{m.rel_path}` ({m.prod_lines} prod lines)")
        entries = extract_file_outline(REPO_ROOT / m.rel_path, min_fn_lines=120)
        shown = [e for e in entries if e[2] == "section" or e[2].startswith("fn (")][:18]
        for start, end, kind, title in shown:
            rng = f"L{start}-L{end}" if end > start else f"L{start}"
            lines.append(f"- `{rng}` [{kind}] `{title}`")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def cmd_generate_doc(out_path: Path) -> int:
    contracts = load_contracts()
    modules, _ = scan_rust_workspace()
    md = build_architecture_markdown(contracts, modules)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(md, encoding="utf-8", newline="\n")
    print(f"Wrote {norm_rel(out_path)} ({len(md.splitlines())} lines)")
    return 0


def cmd_check(strict_doc: bool) -> int:
    contracts = load_contracts()
    modules, _ = scan_rust_workspace()
    errors: List[str] = []

    # 1. Verify all contract paths exist
    for c in contracts["silent_contracts"]:
        for key in ("producers", "artifacts", "consumers"):
            for rel in c[key]:
                if not (REPO_ROOT / rel).exists():
                    errors.append(f"Contract `{c['id']}` references missing {key[:-1]}: {rel}")

    # 2. Verify no NEW or EXPANDED production dependency SCCs beyond baseline
    baseline_sccs = [set(c) for c in contracts.get("known_prod_sccs", [])]
    actual_sccs = [set(c) for c in find_prod_sccs(modules)]
    for comp in actual_sccs:
        if not any(comp.issubset(base) for base in baseline_sccs):
            errors.append(
                f"NEW/EXPANDED production dependency cycle SCC ({len(comp)} modules): "
                + " <-> ".join(sorted(comp))
            )
    resolved_sccs = [sorted(b) for b in baseline_sccs if not any(c & b for c in actual_sccs)]
    shrunk_sccs = [
        (sorted(b), sorted(c))
        for b in baseline_sccs
        for c in actual_sccs
        if c < b
    ]

    # 3. Verify WebView HTML <-> Rust IPC alignment
    ipc_errors, rust_ipc_n, html_ipc_n = check_ipc_alignment()
    errors.extend(ipc_errors)

    # 4. Verify 10 pinned CI held-out match IDs are sourced from splits_7.42a.json
    split_errors, held_out_count = check_held_out_match_ids(contracts)
    errors.extend(split_errors)

    # 5. Check docs/ARCHITECTURE.md presence (and freshness in strict mode)
    if not DEFAULT_DOC_PATH.exists():
        errors.append("Missing docs/ARCHITECTURE.md — run `python tools/arch_map.py generate-doc`")
    elif strict_doc:
        expected_md = build_architecture_markdown(contracts, modules)
        actual_md = DEFAULT_DOC_PATH.read_text(encoding="utf-8", errors="replace")
        if actual_md != expected_md:
            errors.append("docs/ARCHITECTURE.md is stale — run `python tools/arch_map.py generate-doc`")

    if errors:
        print("ARCH CHECK FAILED:")
        for e in errors:
            print(f"  [FAIL] {e}")
        return 1

    print(
        f"[PASS] arch_map check: {len(modules)} Rust files scanned | "
        f"SCCs={len(actual_sccs)}/{len(baseline_sccs)} baseline (0 new/expanded) | "
        f"IPC aligned ({rust_ipc_n} Rust / {html_ipc_n} HTML) | "
        f"{held_out_count} held-out IDs via splits_7.42a.json across {len(contracts['held_out_match_id_sources'])} files"
    )
    if resolved_sccs or shrunk_sccs:
        print("  [TIP] Production dependency cycles shrank! Tighten `known_prod_sccs` in tools/architecture_contracts.json:")
        for b in resolved_sccs:
            print(f"    - Eliminated: {' <-> '.join(b)}")
        for b, c in shrunk_sccs:
            print(f"    - Shrunk ({len(b)} -> {len(c)}): {' <-> '.join(c)}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="R.O.S.H. Architecture Map & Blast-Radius Tool")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_imp = sub.add_parser("impact", help="Show upstream, downstream, silent contracts & verify cmds")
    p_imp.add_argument("files", nargs="*", help="Repo-relative or absolute file paths")
    p_imp.add_argument("--git-diff", action="store_true", help="Inspect modified files from git status")

    p_out = sub.add_parser("outline", help="Print compact line-range outline of a file")
    p_out.add_argument("file", help="File path to outline")
    p_out.add_argument("--min-fn-lines", type=int, default=60, help="Minimum lines to include a function")

    p_doc = sub.add_parser("generate-doc", help="Generate docs/ARCHITECTURE.md")
    p_doc.add_argument("--out", type=Path, default=DEFAULT_DOC_PATH)

    p_chk = sub.add_parser("check", help="Validate architecture contracts, cycles, IPC & held-out IDs")
    p_chk.add_argument("--strict-doc", action="store_true", help="Fail if docs/ARCHITECTURE.md is stale")

    args = parser.parse_args()
    if args.cmd == "impact":
        if not args.git_diff and not args.files:
            parser.error("impact requires at least one file path or --git-diff")
        return cmd_impact(args.files, args.git_diff)
    if args.cmd == "outline":
        return cmd_outline(args.file, args.min_fn_lines)
    if args.cmd == "generate-doc":
        return cmd_generate_doc(args.out)
    if args.cmd == "check":
        return cmd_check(args.strict_doc)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
