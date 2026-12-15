"""HTML links shown in leaderboard cells (ported from coilstellaration)."""

from urllib.parse import quote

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


def make_results_link(results_repo: str, problem_type: str, result_id: str) -> str:
    """A "link" to the result's row in the dataset viewer; blank without an id."""
    if not result_id:
        return ""
    return hyperlink(
        f"https://huggingface.co/datasets/{results_repo}/viewer/{problem_type}/train"
        f"?q={quote(result_id)}",
        "link",
    )
