"""Check runtime import direction between the amac3d package bands."""

from __future__ import annotations

import argparse
import ast
from dataclasses import dataclass
from pathlib import Path

# Lower ranks may be imported by higher ranks. Distinct bands at the same rank
# may not import one another.
LAYERS = {
    "base": 0,
    "numerics": 1,
    "topology": 2,
    "geometry": 3,
    "mesh": 4,
    "records": 5,
    "operators": 6,
    "drivers": 7,
}
PACKAGE_ROOT = Path(__file__).resolve().parents[1] / "src" / "amac3d"


@dataclass(frozen=True)
class Finding:
    path: Path
    line: int
    source: str
    target: str
    status: str

    def __str__(self) -> str:
        return f"{self.path}:{self.line}: {self.source} -> {self.target}: {self.status}"


def _is_type_guard(node: ast.expr) -> bool:
    if isinstance(node, ast.Name):
        return node.id == "TYPE_CHECKING"
    if isinstance(node, ast.Attribute):
        return node.attr == "TYPE_CHECKING" and isinstance(node.value, ast.Name)
    if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.And):
        return any(_is_type_guard(value) for value in node.values)
    return False


class ImportVisitor(ast.NodeVisitor):
    def __init__(self, path: Path, package_root: Path) -> None:
        self.path = path
        self.package_root = package_root
        self.band = path.relative_to(package_root).parts[0]
        self.package_parts = ["amac3d", *path.relative_to(package_root).parts[:-1]]
        self.in_type_guard = False
        self.findings: list[Finding] = []

    def visit_If(self, node: ast.If) -> None:
        self.visit(node.test)
        previous = self.in_type_guard
        self.in_type_guard = previous or _is_type_guard(node.test)
        for child in node.body:
            self.visit(child)
        self.in_type_guard = previous
        for child in node.orelse:
            self.visit(child)

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            self._record(node.lineno, alias.name)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.level:
            prefix = self.package_parts[: len(self.package_parts) - node.level + 1]
            if node.module:
                prefix.extend(node.module.split("."))
            module = ".".join(prefix)
        else:
            module = node.module or ""
        for alias in node.names:
            # ``from amac3d import mesh`` names a band in the imported member.
            # For ordinary module members, the module path already identifies it.
            target = f"{module}.{alias.name}" if module == "amac3d" else module
            self._record(node.lineno, target)

    def _record(self, line: int, module: str) -> None:
        parts = module.split(".")
        target = parts[1] if len(parts) > 1 and parts[0] == "amac3d" else ""
        band_init = self.path.name == "__init__.py" and self.band in LAYERS
        if band_init:
            status = "violation: band __init__.py must contain no imports"
        elif target not in LAYERS or self.band not in LAYERS:
            return
        elif self.in_type_guard:
            status = "type-only"
        elif LAYERS[target] > LAYERS[self.band]:
            status = "violation: upward import"
        elif target != self.band and LAYERS[target] == LAYERS[self.band]:
            status = "violation: same-rank cross-band import"
        else:
            status = "allowed"
        self.findings.append(Finding(self.path, line, self.band, module, status))


def check_layers(package_root: Path = PACKAGE_ROOT) -> list[Finding]:
    findings: list[Finding] = []
    for path in sorted(package_root.rglob("*.py")):
        if path == package_root / "__init__.py":
            continue
        visitor = ImportVisitor(path, package_root)
        visitor.visit(ast.parse(path.read_text(encoding="utf-8"), filename=str(path)))
        findings.extend(visitor.findings)
    return findings


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", action="store_true", help="show every classified import")
    args = parser.parse_args()
    findings = check_layers()
    violations = [finding for finding in findings if finding.status.startswith("violation:")]
    for finding in findings if args.report else violations:
        print(finding)
    print(f"Layer check: {len(violations)} violation(s), {len(findings)} classified import(s)")
    return 0 if args.report or not violations else 1


if __name__ == "__main__":
    raise SystemExit(main())
