"""Guards the rule that the domain and the services ignore the framework.

ChatService must be usable from a script, a worker or the stage 5 agent
without dragging in a web server. If someone later adds a FastAPI import to
one of these modules, or makes it import something that pulls one in, the
test below fails.
"""

import subprocess
import sys

import pytest

WEB_FRAMEWORK_ROOTS = {"fastapi", "starlette"}

FRAMEWORK_FREE_MODULES = [
    "tool_manuals_rag.errors",
    "tool_manuals_rag.services.chat_model",
    "tool_manuals_rag.services.chat_service",
    "tool_manuals_rag.services.fake_chat_model",
]

# Importing in a fresh interpreter is what makes this meaningful: inside the
# test process FastAPI is already in sys.modules, imported by other tests.
PROBE = """
import sys
import {module}  # noqa: F401

leaked = sorted(
    name for name in sys.modules if name.split(".")[0] in {roots!r}
)
print(",".join(leaked))
"""


def _imports_pulled_in_by(module: str) -> str:
    result = subprocess.run(
        [sys.executable, "-c", PROBE.format(module=module, roots=WEB_FRAMEWORK_ROOTS)],
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout.strip()


@pytest.mark.parametrize("module", FRAMEWORK_FREE_MODULES)
def test_module_does_not_import_the_web_framework(module: str) -> None:
    leaked = _imports_pulled_in_by(module)

    assert leaked == "", (
        f"{module} pulled in {leaked}. This layer must stay framework-free; "
        f"put anything HTTP-aware in error_handlers.py or in a controller."
    )


def test_the_probe_detects_a_web_framework_import() -> None:
    """Negative control: the probe above is not vacuously passing."""
    leaked = _imports_pulled_in_by("tool_manuals_rag.error_handlers")

    assert "fastapi" in leaked
    assert "starlette" in leaked
