from pathlib import Path

from runtime_paths import PROJECT_DIR as BASE_DIR, WORKSPACE

WORKSPACE.mkdir(parents=True, exist_ok=True)

_extra_allowed: list[Path] = []


def grant_access(path: str):
    p = Path(path).expanduser().resolve()
    if p not in _extra_allowed:
        _extra_allowed.append(p)
        print(f"[Sandbox] Access granted to: {p}")


def revoke_access(path: str):
    p = Path(path).expanduser().resolve()
    if p in _extra_allowed:
        _extra_allowed.remove(p)


def resolve(path: str) -> Path:
    """Resolve a path, enforcing sandbox. Raises PermissionError if out of bounds."""
    p = Path(path)
    resolved = (WORKSPACE / p).resolve() if not p.is_absolute() else p.resolve()

    if resolved.is_relative_to(WORKSPACE):
        return resolved

    for allowed in _extra_allowed:
        if resolved.is_relative_to(allowed):
            return resolved

    raise PermissionError(
        f"'{path}' is outside the sandbox. "
        "Tell me 'you may access <path>' to grant access."
    )


def workspace_path(relative: str = "") -> Path:
    return resolve(relative) if relative else WORKSPACE
