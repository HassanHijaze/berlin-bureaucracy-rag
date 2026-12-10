import copy
import re

import pytest

from berlin_rag.config import CHUNK_OVERLAP
from berlin_rag.corpus.chunking import (
    LINE_BREAK,
    add_headings,
    body_offset,
    chunk_berlin,
    chunk_heading,
    chunk_legal,
    chunk_vab,
    cut_at,
    heading_prefix,
    list_lead_in,
    merge_small,
    overlap_tail,
    split_to_size,
    statute_title,
)


@pytest.fixture
def chunks():
    return [
        {"text": "x" * 400, "source": "a.md", "index": 0},
        {"text": "Gebühren\nkeine", "source": "a.md", "index": 1},
        {"text": "y" * 400, "source": "a.md", "index": 2},
        {"text": "tiny", "source": "b.md", "index": 0},
    ]


@pytest.fixture
def vab_text():
    sentences = "\n".join(
        f"Dies ist Satz Nummer {number} im ersten Abschnitt." for number in range(40)
    )
    return f"16b.1. Erster Abschnitt\n{sentences}\n16b.2. Zweiter Abschnitt\nKurz."


def test_merge_small(chunks):
    expected_result = [
        {"text": "x" * 400 + "\nGebühren\nkeine", "source": "a.md", "index": 0},
        {"text": "y" * 400, "source": "a.md", "index": 1},
        {"text": "tiny", "source": "b.md", "index": 0},
    ]
    assert merge_small(chunks, min_size=150) == expected_result


def test_merge_small_does_not_change_the_input(chunks):
    original = copy.deepcopy(chunks)
    merge_small(chunks, min_size=150)
    assert chunks == original


def test_cut_at_keeps_every_character():
    text = "aaaa\nbbbb\ncccc"
    assert cut_at(text, LINE_BREAK) == ["aaaa\n", "bbbb\n", "cccc"]


@pytest.mark.parametrize(
    "text, levels, max_size, expected_result",
    [
        ("short", [LINE_BREAK], 10, ["short"]),
        ("aaaa\nbbbb\ncccc", [LINE_BREAK], 10, ["aaaa\nbbbb\n", "cccc"]),
        ("abcdefghij", [], 4, ["abcd", "efgh", "ij"]),
    ],
)
def test_split_to_size(text, levels, max_size, expected_result):
    assert split_to_size(text, levels, max_size) == expected_result


@pytest.mark.parametrize(
    "text, size, expected_result",
    [
        ("First sentence here.\nSecond one.", 15, "Second one."),
        ("Ein Satz. Noch einer.", 12, "Noch einer."),
        ("Erste Zeile\nzweite Zeile ohne Punkt", 30, "zweite Zeile ohne Punkt"),
        ("Siehe Abs. 1 dort.", 10, ""),
        ("no boundary at all here", 10, ""),
    ],
)
def test_overlap_tail(text, size, expected_result):
    assert overlap_tail(text, size) == expected_result


@pytest.mark.parametrize(
    "heading, expected_result",
    [
        (None, ""),
        ("16b.4.1.4 Studiengangwechsel", "[16b.4.1.4 Studiengangwechsel]\n"),
        ("81.2.0. " + "Wort " * 30, "[81.2.0. " + "Wort " * 13 + "Wort …]\n"),
    ],
)
def test_heading_prefix(heading, expected_result):
    assert heading_prefix(heading) == expected_result


@pytest.mark.parametrize(
    "text, expected_result",
    [
        ("§ 1 Kurz\n(1) Short rule.", ["§ 1 Kurz\n(1) Short rule."]),
        (
            "§ 17 Anmeldung\n(1) " + "x" * 400 + "\n(2) " + "y" * 400,
            ["§ 17 Anmeldung\n(1) " + "x" * 400, "[§ 17 Anmeldung]\n(2) " + "y" * 400],
        ),
    ],
)
def test_chunk_legal(text, expected_result):
    assert chunk_legal(text, max_size=750) == expected_result


def test_chunk_vab_respects_size_heading_and_overlap(vab_text):
    result = chunk_vab(vab_text, section_number="16", max_size=750)

    first_section, last = result[:-1], result[-1]
    assert all(len(chunk) <= 750 for chunk in result)
    assert first_section[0].startswith("16b.1. Erster Abschnitt")
    assert all(
        chunk.startswith("[16b.1. Erster Abschnitt]\n") for chunk in first_section[1:]
    )
    for previous, chunk in zip(first_section, first_section[1:], strict=False):
        overlap_start, previous_end = chunk.split("\n")[1], previous.split("\n")[-1]
        # The next chunk repeats the end of the previous one only with overlap.
        assert (overlap_start in previous.split("\n")) == bool(CHUNK_OVERLAP)
        assert (previous_end in chunk) == bool(CHUNK_OVERLAP)
    assert last == "16b.2. Zweiter Abschnitt\nKurz."


def test_chunk_vab_loses_no_sentence(vab_text):
    joined = "\n".join(chunk_vab(vab_text, section_number="16", max_size=750))
    for sentence in re.findall(
        r"Dies ist Satz Nummer \d+ im ersten Abschnitt\.", vab_text
    ):
        assert sentence in joined


@pytest.mark.parametrize(
    "text, expected_result",
    [
        (
            "Intro text\nVoraussetzungen\nA flat\nGebühren\nkeine",
            ["Intro text\nVoraussetzungen\nA flat\nGebühren\nkeine"],
        ),
        ("No headings here", ["No headings here"]),
    ],
)
def test_chunk_berlin(text, expected_result):
    assert chunk_berlin(text) == expected_result


def test_chunk_berlin_starts_a_long_section_at_its_heading():
    text = "## Erster\n" + "Ein Satz hier. " * 60 + "\n## Zweiter\nKurzer Inhalt."

    result = chunk_berlin(text, max_size=750)

    assert result[0].startswith("## Erster")
    assert result[-1] == "## Zweiter\nKurzer Inhalt."
    assert all(len(chunk) <= 750 for chunk in result)


STATUTE = (
    "\n§ 6 Versicherungsfreiheit\n(1) Versicherungsfrei sind\n"
    "1.  \nArbeiter,\n2.  \nBeamte,\n(2) Satz zwei.\n"
)


@pytest.mark.parametrize(
    "name, text, expected_result",
    [
        ("sgb_de_6.txt", STATUTE, "§ 6 SGB V Versicherungsfreiheit"),
        (
            "bmg_en_20.txt",
            "Section 20 \nDefinition of residence \nText",
            "Section 20 BMG – Definition of residence",
        ),
        ("xyz_de_1.txt", "§ 1 Titel\nText", "§ 1 Titel"),
        ("bmg_de_1.txt", "Freier Text\nmehr", "Freier Text"),
    ],
)
def test_statute_title(name, text, expected_result):
    assert statute_title(name, text) == expected_result


@pytest.mark.parametrize(
    "probe, expected_result",
    [
        ("(1) Versicherungsfrei", ""),
        ("sind", ""),
        ("1.  ", "(1) Versicherungsfrei sind:"),
        ("Arbeiter", "(1) Versicherungsfrei sind:"),
        ("Beamte", "(1) Versicherungsfrei sind:"),
        ("(2) Satz", ""),
        ("Satz zwei", ""),
    ],
)
def test_list_lead_in(probe, expected_result):
    assert list_lead_in(STATUTE, STATUTE.index(probe)) == expected_result


@pytest.mark.parametrize(
    "name, text, probe, expected_result",
    [
        (
            "sgb_de_6.txt",
            STATUTE,
            "Beamte",
            "§ 6 SGB V Versicherungsfreiheit – (1) Versicherungsfrei sind:",
        ),
        (
            "vab_a16b.txt",
            "16b.1. Studium\nText\n16b.2. Arbeit\nMehr",
            "Mehr",
            "VAB A.16b (§ 16b AufenthG) – 16b.2. Arbeit",
        ),
        ("vab_a81.txt", "Text ohne Kopf", "Text", "VAB A.81 (§ 81 AufenthG)"),
        (
            "lea_studium.md",
            "Intro\nVoraussetzungen\nText",
            "Text",
            "LEA Berlin: Studium – Voraussetzungen",
        ),
        ("x.md", "# Titel\nText\n## Kosten\nkeine", "keine", "x – Kosten"),
        ("x.md", "Intro\nText", "Text", "x"),
    ],
)
def test_chunk_heading(name, text, probe, expected_result):
    assert chunk_heading(name, text, text.index(probe)) == expected_result


def test_body_offset_matches_across_the_overlap_line_break():
    text = "Erster Satz. Zweiter Satz.\nDritter Satz."
    assert body_offset(text, "Zweiter Satz.\nDritter", 0) == text.index("Zweiter")
    assert body_offset(text, "Fehlt ganz", 5) == 5


def test_add_headings_replaces_the_old_bracket_heading():
    documents = [{"name": "sgb_de_6.txt", "text": STATUTE}]
    chunks = [
        {
            "text": "[sgb_de_6.txt]\n§ 6 Versicherungsfreiheit\n(1)",
            "source": "sgb_de_6.txt",
            "index": 0,
        },
        {
            "text": "[sgb_de_6.txt]\n[§ 6 Versicherungsfreiheit]\nBeamte,",
            "source": "sgb_de_6.txt",
            "index": 1,
        },
    ]
    expected_result = [
        "[sgb_de_6.txt]\n[§ 6 SGB V Versicherungsfreiheit]\n"
        "§ 6 Versicherungsfreiheit\n(1)",
        "[sgb_de_6.txt]\n"
        "[§ 6 SGB V Versicherungsfreiheit – (1) Versicherungsfrei sind:]\nBeamte,",
    ]
    original = copy.deepcopy(chunks)

    result = add_headings(chunks, documents)

    assert [chunk["text"] for chunk in result] == expected_result
    assert [chunk["index"] for chunk in result] == [0, 1]
    assert chunks == original
