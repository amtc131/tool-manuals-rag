"""Guards the rule that domain errors do not depend on the web framework.

The services layer must be able to raise AppError subclasses without
importing FastAPI. If someone later adds a FastAPI import to errors.py, or
makes it import a module that pulls one in, this test fails.
"""

import subprocess
import sys

WEB_FRAMEWORK_ROOTS = {"fastapi", "starlette"}

# Importing in a fresh interpreter is what makes this meaningful: inside the
# test process FastAPI is already in sys.modules, imported by other tests.
PROBE = """
import sys
import tool_manuals_rag.errors  # noqa: F401

leaked = sorted(
    name for name in sys.modules if name.split(".")[0] in {roots!r}
)
print(",".join(leaked))
""".format(roots=WEB_FRAMEWORK_ROOTS)


def _import_in_fresh_interpreter(probe: str) -> str:
    result = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout.strip()


def test_errors_module_does_not_import_the_web_framework() -> None:
    leaked = _import_in_fresh_interpreter(PROBE)

    assert leaked == "", (
        f"tool_manuals_rag.errors pulled in {leaked}. Domain errors must stay "
        f"framework-free; put anything HTTP-aware in error_handlers.py."
    )


def test_the_probe_detects_a_web_framework_import() -> None:
    """Negative control: the probe above is not vacuously passing."""
    leaked = _import_in_fresh_interpreter(
        PROBE.replace(
            "import tool_manuals_rag.errors",
            "import tool_manuals_rag.error_handlers",
        )
    )

    assert "fastapi" in leaked
    assert "starlette" in leaked
