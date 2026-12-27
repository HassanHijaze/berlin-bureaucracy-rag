"""Static checks that the web UI never renders model or user text as HTML.

The page builds its result with ``innerHTML``, so every interpolated value
must be escaped, a number, or a constant. These tests read
berlin_rag/static/index.html; they do not run the JavaScript.
"""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
INDEX = ROOT / "berlin_rag" / "static" / "index.html"
CORPUS = ROOT / "data" / "corpus"
# Every ${...} in the page, with why it is safe.
SAFE_INTERPOLATIONS = {
    "path",  # from the constant STATUTE_PATHS
    "section",  # from a cited corpus filename (letters, digits, _ . - only)
    "label",  # escapeHtml(source.label)
    "url",  # from the constant SOURCE_URLS, or built from path and section above
    "kind",  # a constant string
    "link",  # built from label and url above
    "items",  # built from the safe parts above
    "sources.length",
    'data.sources.length === 1 ? "" : "s"',
    "data.sources.length",
    "formatAnswer(data.answer)",  # escapes before formatting
    "renderSources(data.sources)",
    "escapeHtml(question)",
    "tag",  # a constant string
    "body",  # formatAnswer / renderSources or a constant
    "Number(data.elapsed_seconds).toFixed(1)",
    'data.refused ? "" : \'<button class="btn btn-quiet" type="button" '
    'id="copy">Copy answer</button>\'',
    "escapeHtml(message)",
    "style",  # a constant class name
    "MAX_CHARS",
    "input.value.length",
    "health.documents",  # set with textContent
    "i",
    "topic.name",  # from the constant TOPICS
}


@pytest.fixture(scope="module")
def page():
    return INDEX.read_text("utf-8")


def function_body(page: str, name: str) -> str:
    """The source of one JavaScript function in the page."""
    start = page.index(f"function {name}(")
    depth = 0
    for position in range(page.index("{", start), len(page)):
        depth += {"{": 1, "}": -1}.get(page[position], 0)
        if depth == 0:
            return page[start : position + 1]
    raise ValueError(name)


def test_every_interpolation_is_known_to_be_safe(page):
    found = set(re.findall(r"\$\{([^}]*)\}", page))

    assert found - SAFE_INTERPOLATIONS == set()


def test_answer_text_is_escaped_before_it_is_formatted(page):
    body = function_body(page, "formatAnswer")

    assert "return escapeHtml(text)" in body


def test_escape_covers_tags_quotes_and_ampersands(page):
    body = function_body(page, "escapeHtml")

    for character in ("&", "<", ">", '"', "'"):
        assert f"/{character}/g" in body


def test_formatting_adds_only_basic_tags(page):
    # No links, images or attributes come from the answer text.
    for name in ("bold", "formatAnswer"):
        tags = set(re.findall(r"<(/?\w+)", function_body(page, name)))
        assert tags <= {"b", "/b", "p", "/p", "ul", "/ul", "ol", "/ol", "li", "/li"}


def test_waiting_shows_the_progress_steps_in_order(page):
    texts = re.findall(r'\{after: (\d+), text: "([^"]+)"\}', page)

    assert [text for _, text in texts] == [
        "Checking question…",
        "Searching sources…",
        "Writing answer…",
    ]
    assert [int(after) for after, _ in texts] == sorted(int(a) for a, _ in texts)


def test_progress_steps_are_set_as_text_not_html(page):
    body = function_body(page, "renderLoading")

    assert "step.textContent = text" in body
    assert "step.innerHTML" not in body


@pytest.mark.parametrize("name", ["renderLoading", "renderAnswer", "renderError"])
def test_progress_timers_stop_before_new_content(page, name):
    assert "stopProgress();" in function_body(page, name)


def test_language_hint_matches_the_readme(page):
    assert "Any language (tested in English, German and Arabic)" in page
    assert "English or German" not in page


def test_reply_without_sources_gets_no_source_count_tag(page):
    body = function_body(page, "renderAnswer")

    assert ": data.sources.length" in body


def test_limit_errors_show_the_servers_message_escaped(page):
    body = function_body(page, "renderError")

    # The server says which daily limit was hit (the demo's or the visitor's).
    assert "message = detail ||" in body
    assert "escapeHtml(message)" in body


def source_urls(page: str) -> dict[str, str]:
    """The SOURCE_URLS list of the page: corpus filename -> address."""
    block = re.search(r"const SOURCE_URLS = \{\n(.*?)\n\};", page, re.DOTALL).group(1)
    entry_line = re.compile(r'  "([^"]+)": "([^"]+)",')
    entries = [entry_line.fullmatch(line) for line in block.split("\n")]
    assert all(entries), "every line must be one file and one address"
    return {entry[1]: entry[2] for entry in entries}


def test_every_linked_source_file_exists_in_the_corpus(page):
    corpus_files = {path.name for path in CORPUS.rglob("*") if path.is_file()}

    assert source_urls(page).keys() - corpus_files == set()


def test_every_source_address_is_https(page):
    urls = source_urls(page)

    assert urls
    assert [url for url in urls.values() if not url.startswith("https://")] == []


def test_pages_and_guidance_use_the_source_addresses(page):
    body = function_body(page, "describeSource")

    assert body.count("url: SOURCE_URLS[source.file] || null") == 2
