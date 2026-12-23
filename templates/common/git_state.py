def git_state(root: Path) -> dict[str, Any]:
    """Describe the Git state, also without a repository or without commits.

    Args:
        root: Project folder.

    Returns:
        Commit hash or None, and whether there are uncommitted changes.
    """

    def git(*arguments: str) -> str | None:
        try:
            result = subprocess.run(
                ["git", *arguments], cwd=root, capture_output=True, text=True, check=False
            )
        except FileNotFoundError:
            return None
        return result.stdout.strip() if result.returncode == 0 else None

    status = git("status", "--porcelain")
    return {
        "commit": git("rev-parse", "--verify", "--quiet", "HEAD"),
        "uncommitted_changes": None if status is None else bool(status),
    }
