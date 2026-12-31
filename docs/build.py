"""Stage public handbook chapters for mdBook and check the resulting navigation."""

import os
import re
import shutil
import subprocess
from html.parser import HTMLParser
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
OUTPUT = ROOT / "target/handbook"
REPO = "https://github.com/knoguchi/tensor-engine/blob/develop/"
SUMMARY = Path("docs/SUMMARY.md")
LINK = re.compile(r"\]\(([^)]+)\)")


def stage(src):
    summary = (ROOT / SUMMARY).read_text()
    chapters = {(DOCS / name).resolve().relative_to(ROOT) for name in LINK.findall(summary)}

    # Only SUMMARY entries become chapters, search entries or print pages.
    # Keep the source tree intact for GitHub and local development.
    def require_public(path):
        if path.is_relative_to("docs/internal") or path.is_relative_to("benchmarks"):
            raise SystemExit(f"Development material in handbook: {path}")

    for chapter in chapters:
        require_public(chapter)

    def rewrite(match):
        url = urlsplit(match[1])
        if url.scheme or not url.path:
            return match[0]
        dest = (ROOT / source.parent / url.path).resolve().relative_to(ROOT)
        require_public(dest)
        if not (ROOT / dest).is_file():
            raise SystemExit(f"{source}: missing {dest}")
        if dest == SUMMARY or dest not in chapters:
            target = REPO + str(dest)
        else:
            target = os.path.relpath(dest, page.parent).replace("README.md", "index.md")
        return "](" + url._replace(path=target).geturl() + ")"

    videos = {}
    for source in sorted(chapters | {SUMMARY}):
        page = Path("SUMMARY.md") if source == SUMMARY else source
        if page.name == "README.md":
            page = page.with_name("index.md")
        text = (ROOT / source).read_text()
        # Keep code examples byte-for-byte identical to the tested originals.
        parts = re.split(r"(^```.*?^```$)", text, flags=re.M | re.S)
        for i in range(0, len(parts), 2):
            prose = re.sub(r"(?m)^\[!\[.*\n", "", parts[i])
            prose = re.sub(r"\[(`[\w:]+`)\](?!\()", r"\1", prose)
            if source == Path("README.md"):
                prose = re.sub(r"(?m)^\[Read the handbook\].*\n", "", prose)
            parts[i] = LINK.sub(rewrite, prose)
        (src / page).parent.mkdir(parents=True, exist_ok=True)
        (src / page).write_text("".join(parts))
        for video in re.findall(r'<video [^>]*src="([^"]+)"', text):
            asset = source.parent / video
            if asset.is_absolute() or ".." in asset.parts or asset.suffix != ".mp4":
                raise SystemExit(f"Unexpected video path {video}")
            (src / asset).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / asset, src / asset)
            if videos.setdefault(video, asset) != asset:
                raise SystemExit(f"Ambiguous video path in print edition: {video}")
    return videos


class Links(HTMLParser):
    def __init__(self, page):
        super().__init__()
        self.ids = set()
        self.links = []
        self.feed(page.read_text())

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if "id" in attrs:
            self.ids.add(attrs["id"])
        if tag == "video" and "src" in attrs:
            self.links.append(attrs["src"])
        if tag == "a" and "href" in attrs:
            self.links.append(attrs["href"])


def check():
    pages = {path: Links(path) for path in OUTPUT.rglob("*.html")}
    for page, html in pages.items():
        for link in html.links:
            url = urlsplit(link)
            if url.scheme or url.netloc:
                continue
            dest = (page.parent / unquote(url.path)).resolve() if url.path else page
            if not dest.is_file() or (url.fragment and
                    (dest not in pages or unquote(url.fragment) not in pages[dest].ids)):
                raise SystemExit(f"{page.relative_to(OUTPUT)}: broken link {link}")
    print(f"Checked links in {len(pages)} HTML files")


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        book = Path(directory)
        for name in ("book.toml", "mermaid.min.js", "mermaid-init.js"):
            shutil.copy2(DOCS / name, book / name)
        videos = stage(book / "src")
        subprocess.run(["mdbook", "build", book, "--dest-dir", OUTPUT], check=True)
    # mdBook rewrites links for the combined edition but leaves video URLs alone.
    printed = OUTPUT / "print.html"
    if printed.exists() and videos:
        html = printed.read_text()
        for video, asset in videos.items():
            html = html.replace(f'src="{video}"', f'src="{asset.as_posix()}"')
        printed.write_text(html)
    check()
