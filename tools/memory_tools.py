import sandbox

NOTES_DIR = sandbox.WORKSPACE / "notes"


def write_note(title: str, content: str) -> str:
    slug = title.lower().replace(" ", "_").replace("/", "-")
    path = sandbox.resolve(f"notes/{slug}.md")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"# {title}\n\n{content}", encoding="utf-8")
    return f"Note saved: notes/{slug}.md"


def read_notes() -> str:
    if not NOTES_DIR.exists() or not list(NOTES_DIR.glob("*.md")):
        return "(no notes yet)"
    parts = []
    for p in sorted(NOTES_DIR.glob("*.md")):
        if p.resolve().is_relative_to(sandbox.WORKSPACE):
            parts.append(p.read_text(encoding="utf-8"))
    return "\n\n---\n\n".join(parts)


def delete_note(title: str) -> str:
    slug = title.lower().replace(" ", "_").replace("/", "-")
    path = sandbox.resolve(f"notes/{slug}.md")
    if not path.exists():
        return f"Note not found: {title}"
    path.unlink()
    return f"Deleted: notes/{slug}.md"
