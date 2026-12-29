"""Guards the rule that the domain and the services ignore the framework.

ChatService must be usable from a script, a worker or the stage 5 agent
without dragging in a web server, and the ingestion command line must run
without one at all. If someone later adds a FastAPI import to one of these
modules, or makes it import something that pulls one in, the test fails.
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
    "tool_manuals_rag.services.ingestion_service",
    "tool_manuals_rag.language",
    "tool_manuals_rag.agent.prompts",
    "tool_manuals_rag.rag.retriever",
    "tool_manuals_rag.rag.evaluation",
    # Where every fake-versus-real choice is made. The CLI builds the same
    # services as the web application, so this must not need a web server.
    "tool_manuals_rag.composition",
    "tool_manuals_rag.rag.documents",
    "tool_manuals_rag.rag.loaders",
    "tool_manuals_rag.rag.chunking",
    "tool_manuals_rag.rag.embeddings",
    "tool_manuals_rag.rag.index",
    # The command line runs ingestion without a web server at all.
    "tool_manuals_rag.cli",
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
