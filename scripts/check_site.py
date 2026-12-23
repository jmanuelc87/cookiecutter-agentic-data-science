"""Check the built site: links, anchors, outside resources and private information."""

import argparse
import re
import sys
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urljoin, urlsplit

TEMPLATE = Path(__file__).resolve().parents[1]
CONFIG = TEMPLATE / "mkdocs.yml"
SITE = TEMPLATE / "site"

PRIVATE = {
    "a local path": r"/(?:Users|home|private|var/folders)/\w",
    "an email address": r"[\w.+-]+@[\w-]+\.[a-z]{2,}\b",
    "a secret": r"AKIA[0-9A-Z]{16}|gh[pousr]_\w{30,}|github_pat_\w{20,}|sk-[\w-]{20,}|BEGIN [A-Z ]*PRIVATE KEY",
}


class Page(HTMLParser):
    """The links, anchors and loaded resources of one page."""

    def __init__(self, text: str) -> None:
        super().__init__()
        self.links: list[str] = []
        self.resources: list[str] = []
        self.anchors: set[str] = set()
        self.feed(text)

    def handle_starttag(self, tag: str, attributes: list[tuple[str, str | None]]) -> None:
        values = {name: value or "" for name, value in attributes}
        self.anchors |= {values[name] for name in ("id", "name") if name in values}
        if tag == "a" and "href" in values:
            self.links.append(values["href"])
        if tag == "link" and values.get("rel") not in {"canonical", "next", "prev", "alternate"}:
            self.resources.append(values.get("href", ""))
        if "src" in values:
            self.resources.append(values["src"])


def site_url(config: Path = CONFIG) -> str:
    """Read the address of the site."""
    match = re.search(r"^site_url: (\S+)$", config.read_text(encoding="utf-8"), re.MULTILINE)
    if not match:
        raise ValueError("mkdocs.yml has no site_url")
    return match[1]


def find_file(site: Path, base: str, path: str) -> Path | None:
    """Find the file that GitHub Pages serves for a path, if there is one."""
    if not path.startswith(base):
        return None
    file = site / unquote(path.removeprefix(base))
    if path.endswith("/"):
        file /= "index.html"
    return file if file.is_file() else None


def check(site: Path, address: str) -> tuple[list[str], set[str]]:
    """Return the problems of the site and its external links."""
    base = urlsplit(address).path
    host = urlsplit(address).netloc
    pages = {path: Page(path.read_text(encoding="utf-8")) for path in site.rglob("*.html")}
    problems, external = [], set()
    if not pages:
        problems.append(f"{site} has no pages")
    for path, page in pages.items():
        name = path.relative_to(site).as_posix()
        url = urljoin(address, name.removesuffix("index.html"))
        for target in [*page.links, *page.resources]:
            parts = urlsplit(urljoin(url, target))
            if parts.scheme not in {"http", "https"}:
                continue
            if parts.netloc != host:
                external.add(urljoin(url, target))
                if target in page.resources:
                    problems.append(f"{name}: loads {target} from another site")
                continue
            file = find_file(site, base, parts.path)
            if file is None:
                problems.append(f"{name}: {target} does not exist under {base}")
                continue
            anchors = pages[file].anchors if file in pages else {parts.fragment}
            if parts.fragment and unquote(parts.fragment) not in anchors:
                problems.append(f"{name}: {target} has no such section")
        for kind, pattern in PRIVATE.items():
            if match := re.search(pattern, path.read_text(encoding="utf-8")):
                problems.append(f"{name}: contains {kind}: {match[0]}")
    return problems, external


def check_external(link: str) -> str | None:
    """Return a problem if a page on another site cannot be opened."""
    request = urllib.request.Request(link, headers={"User-Agent": "Mozilla/5.0 (link check)"})
    try:
        with urllib.request.urlopen(request, timeout=30):
            return None
    except (urllib.error.URLError, TimeoutError) as error:
        return f"{link}: {error}"


def main() -> int:
    """Check the site and report every problem."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--external", action="store_true", help="open the external links instead")
    arguments = parser.parse_args()
    problems, external = check(SITE, site_url())
    if arguments.external:
        # The edit links need a login, and new pages are not on GitHub yet.
        links = sorted(link for link in external if "/edit/" not in link)
        with ThreadPoolExecutor(max_workers=8) as pool:
            problems = list(filter(None, pool.map(check_external, links)))
        print(f"Opened {len(links)} external links.")
    print("\n".join(problems) or "No problems found.")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
