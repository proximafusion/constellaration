"""HTML links shown in leaderboard cells (ported from coilstellaration)."""

LINK_STYLE = (
    "color: var(--link-text-color); "
    "text-decoration: underline;text-decoration-style: dotted;"
)


def hyperlink(link: str, text: str) -> str:
    """`text` linked to `link`, opening in a new tab."""
    return (
        f'<a target="_blank" rel="noopener noreferrer" href="{link}" '
        f'style="{LINK_STYLE}">{text}</a>'
    )


def make_user_link(username: str) -> str:
    """The username, linked to its Hugging Face profile; blank without one."""
    if not username:
        return ""
    return hyperlink(f"https://huggingface.co/{username}", username)


def make_results_link(results_repo: str, path: str) -> str:
    """A "link" to `path` in the `results_repo` dataset; blank without a path."""
    if not path:
        return ""
    return hyperlink(
        f"https://huggingface.co/datasets/{results_repo}/blob/main/{path}", "link"
    )
