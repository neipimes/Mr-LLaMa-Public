"""Extract walkthrough links from the CTFChallengesLinks.html page.

The script reads the HTML page, finds walkthrough anchors, and writes a CSV
with the same single-column format as links.csv.
"""

from __future__ import annotations

import csv
import sys
from html.parser import HTMLParser
from pathlib import Path


class WalkthroughLinkParser(HTMLParser):
	def __init__(self) -> None:
		super().__init__()
		self._in_anchor = False
		self._current_href: str | None = None
		self._current_text_parts: list[str] = []
		self.links: list[str] = []
		self._seen: set[str] = set()

	def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
		if tag.lower() != "a":
			return

		attributes = dict(attrs)
		href = attributes.get("href")
		if not href:
			return

		self._in_anchor = True
		self._current_href = href.strip()
		self._current_text_parts = []

	def handle_data(self, data: str) -> None:
		if self._in_anchor:
			self._current_text_parts.append(data)

	def handle_endtag(self, tag: str) -> None:
		if tag.lower() != "a" or not self._in_anchor:
			return

		anchor_text = " ".join("".join(self._current_text_parts).split()).strip()
		href = (self._current_href or "").strip()

		if href and href not in self._seen:
			if href[0:5] != "https":
				href = "https://hackingarticles.in" + href
			self.links.append(href)
			self._seen.add(href)

		self._in_anchor = False
		self._current_href = None
		self._current_text_parts = []

	@staticmethod
	def _looks_like_walkthrough(text: str, href: str) -> bool:
		normalized_text = text.lower()
		normalized_href = href.lower()
		return "walkthrough" in normalized_text and "hackingarticles.in" in normalized_href


def extract_walkthrough_links(html_path: Path) -> list[str]:
	parser = WalkthroughLinkParser()
	parser.feed(html_path.read_text(encoding="utf-8", errors="replace"))
	return parser.links


def write_links_csv(output_path: Path, links: list[str]) -> None:
	output_path.parent.mkdir(parents=True, exist_ok=True)

	with output_path.open("w", encoding="utf-8", newline="") as file:
		writer = csv.writer(file, quoting=csv.QUOTE_ALL)
		writer.writerow(["Link"])
		for link in links:
			writer.writerow([link])


def main() -> int:
	base_dir = Path(__file__).resolve().parent
	html_path = Path(sys.argv[1]) if len(sys.argv) > 1 else base_dir / "CTFChallengesLinks.html"
	output_path = Path(sys.argv[2]) if len(sys.argv) > 2 else base_dir / "links.csv"

	if not html_path.exists():
		print(f"Input file not found: {html_path}")
		return 1

	links = extract_walkthrough_links(html_path)
	write_links_csv(output_path, links)

	print(f"Extracted {len(links)} walkthrough links to {output_path}")
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
