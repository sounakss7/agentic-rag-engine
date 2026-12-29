"""
NexusRAG Python Code Interpreter Sandbox.
Executes mathematical and tabular calculations deterministically using Pandas and NumPy
inside an AST-validated, isolated subprocess with strict timeout enforcement.
"""

import ast
import json
import os
import subprocess
import sys
import tempfile
from typing import Any, Dict, List, Optional, Tuple

from backend.app.core.config import settings
from backend.app.core.llm import generate_content_with_cascade, get_genai_client
from backend.app.core.logging import logger

ALLOWED_MODULES = frozenset({
    "pandas",
    "numpy",
    "math",
    "statistics",
    "datetime",
    "decimal",
    "collections",
    "itertools",
    "re",
})

BLOCKED_CALLS = frozenset({
    "open",
    "eval",
    "exec",
    "compile",
    "__import__",
    "getattr",
    "setattr",
    "delattr",
    "globals",
    "locals",
    "vars",
    "dir",
    "breakpoint",
    "input",
    "exit",
    "quit",
    "memoryview",
})

BLOCKED_ATTRS = frozenset({
    "gi_frame",
    "gi_code",
    "f_globals",
    "f_locals",
    "f_builtins",
    "func_globals",
    "func_code",
    "cr_frame",
    "ag_frame",
})

_SUBPROCESS_RUNNER = r'''
import builtins
import json
import math
import statistics
import sys
import numpy as np
import pandas as pd

ALLOWED = set(json.loads(sys.argv[1]))
USER_CODE = sys.argv[2]

_real_import = builtins.__import__
def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    top = name.split(".")[0]
    if level != 0 or top not in ALLOWED:
        raise ImportError(f"Import of '{name}' is blocked by sandbox policy.")
    return _real_import(name, globals, locals, fromlist, level)

SAFE_BUILTINS = {
    "__import__": _safe_import,
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "dict": dict,
    "enumerate": enumerate,
    "filter": filter,
    "float": float,
    "format": format,
    "frozenset": frozenset,
    "int": int,
    "isinstance": isinstance,
    "len": len,
    "list": list,
    "map": map,
    "max": max,
    "min": min,
    "pow": pow,
    "print": print,
    "range": range,
    "repr": repr,
    "reversed": reversed,
    "round": round,
    "set": set,
    "slice": slice,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "zip": zip,
    "Exception": Exception,
    "ValueError": ValueError,
    "TypeError": TypeError,
    "KeyError": KeyError,
    "ZeroDivisionError": ZeroDivisionError,
}

env = {
    "__builtins__": SAFE_BUILTINS,
    "np": np,
    "numpy": np,
    "pd": pd,
    "pandas": pd,
    "math": math,
    "statistics": statistics,
}

exec(compile(USER_CODE, "<nexus_sandbox>", "exec"), env, env)
'''


class _SandboxASTValidator(ast.NodeVisitor):
    """Static AST security check rejecting unsafe imports, builtins, and dunder access."""

    def __init__(self) -> None:
        self.violation: Optional[str] = None

    def _fail(self, reason: str) -> None:
        if self.violation is None:
            self.violation = reason

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            top = alias.name.split(".")[0]
            if top not in ALLOWED_MODULES:
                self._fail(f"Disallowed module import: '{alias.name}'")
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.level != 0 or not node.module:
            self._fail("Relative imports are not allowed.")
        else:
            top = node.module.split(".")[0]
            if top not in ALLOWED_MODULES:
                self._fail(f"Disallowed module import: '{node.module}'")
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        if isinstance(node.func, ast.Name) and node.func.id in BLOCKED_CALLS:
            self._fail(f"Disallowed function call: '{node.func.id}'")
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        if node.id in BLOCKED_CALLS or (node.id.startswith("__") and node.id.endswith("__")):
            self._fail(f"Disallowed identifier: '{node.id}'")
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if (node.attr.startswith("__") and node.attr.endswith("__")) or node.attr in BLOCKED_ATTRS:
            self._fail(f"Disallowed attribute access: '{node.attr}'")
        self.generic_visit(node)


class CodeExecutionSandbox:
    """AST-validated, subprocess-isolated Python execution sandbox for quantitative reasoning."""

    @staticmethod
    def validate_code(python_code: str) -> Tuple[bool, str]:
        """Validates syntax and enforces AST security rules before execution."""
        if not python_code or not python_code.strip():
            return False, "Empty code snippet provided."
        if len(python_code) > 20000:
            return False, "Code snippet exceeds maximum allowed length (20KB)."

        try:
            tree = ast.parse(python_code, mode="exec")
        except SyntaxError as e:
            return False, f"SyntaxError: {e}"

        validator = _SandboxASTValidator()
        validator.visit(tree)
        if validator.violation:
            return False, validator.violation
        return True, "OK"

    def generate_calculation_code(self, query: str, context_chunks: List[Dict[str, Any]]) -> Optional[str]:
        """Uses LLM to write a standalone pandas/numpy script to compute the numerical answer."""
        calc_triggers = [
            "calculate", "compute", "sum", "average", "ratio",
            "difference", "growth", "margin", "%", "percent", "divide", "multiply"
        ]
        if not any(t in query.lower() for t in calc_triggers):
            return None

        has_digits = any(c.isdigit() for c in query) or any(
            any(char.isdigit() for char in c.get("content", "")) for c in context_chunks
        )
        if not has_digits or not get_genai_client():
            return None

        tables_text = "\n\n".join([
            f"--- Context {idx + 1} ---\n{c.get('parent_content') or c.get('content', '')}"
            for idx, c in enumerate(context_chunks)
        ])

        prompt = (
            "You are an expert financial and statistical programmer.\n"
            "Given the user query and context containing data or tables, write a standalone Python script "
            "to calculate the exact numerical result.\n"
            "Rules:\n"
            "1. Only use `pandas` (`pd`), `numpy` (`np`), `math`, or `statistics`.\n"
            "2. Do not perform file I/O, network requests, or OS operations.\n"
            "3. Define any data structures explicitly from the context.\n"
            "4. Print clear, formatted final answers with units or percentages using `print(...)`.\n"
            "5. Return ONLY executable python code enclosed in ```python ... ``` blocks.\n\n"
            f"User Query: {query}\n\n"
            f"Available Data Context:\n{tables_text[:6000]}\n\n"
            "Python Script:"
        )

        raw = generate_content_with_cascade(prompt, context_label="CodeGenerator")
        if not raw:
            return None

        if "```python" in raw:
            return raw.split("```python", 1)[1].split("```", 1)[0].strip()
        if "```" in raw:
            return raw.split("```", 1)[1].split("```", 1)[0].strip()
        return raw.strip()

    @staticmethod
    def _minimal_env() -> Dict[str, str]:
        """Builds a scrubbed environment without API keys or secrets."""
        env: Dict[str, str] = {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
        for key in ("PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP"):
            if key in os.environ:
                env[key] = os.environ[key]
        return env

    def execute_code(
        self,
        python_code: str,
        timeout_seconds: Optional[int] = None,
    ) -> Tuple[bool, str]:
        """
        Executes validated Python code in an isolated child process with a strict timeout.
        Returns:
            Tuple of (success: bool, output: str)
        """
        is_valid, reason = self.validate_code(python_code)
        if not is_valid:
            logger.warning(f"Sandbox blocked unsafe code: {reason}")
            return False, f"Security Policy Violation: {reason}"

        timeout = timeout_seconds or settings.SANDBOX_TIMEOUT_SECONDS
        allowed_json = json.dumps(sorted(ALLOWED_MODULES))

        with tempfile.TemporaryDirectory(prefix="nexus_sandbox_") as tmpdir:
            try:
                proc = subprocess.run(
                    [sys.executable, "-I", "-c", _SUBPROCESS_RUNNER, allowed_json, python_code],
                    cwd=tmpdir,
                    env=self._minimal_env(),
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                )
            except subprocess.TimeoutExpired:
                return False, f"Execution Error: Sandbox timed out after {timeout}s."
            except Exception as e:
                return False, f"Execution Error: {type(e).__name__}: {e}"

        stdout = (proc.stdout or "").strip()[:10000]
        stderr = (proc.stderr or "").strip()[:4000]

        if proc.returncode != 0:
            err_msg = stderr.splitlines()[-1] if stderr else f"Exit code {proc.returncode}"
            return False, f"Execution Error: {err_msg}"

        return True, stdout if stdout else "Script executed successfully with no stdout."
