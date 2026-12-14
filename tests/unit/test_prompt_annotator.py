'''
File:   test_prompt_annotator.py
Brief:  Unit tests for the inline prompt annotation markup engine.
Author: Mistress-Lukutar
Date:   2026-12-14
Version: v0.9.0
'''

from __future__ import annotations

import pytest
from comfyui_lukutar_nodes.core.prompt_annotator import (
    DEFAULT_LABEL,
    AnnotatedPrompt,
    PromptAnnotateError,
    annotation_string,
    edit_segment,
    labels_text,
    parse_annotated_prompt,
    prompt_for_labels,
    segment_text,
    to_impact_wildcard,
    to_markup,
)
from comfyui_lukutar_nodes.nodes.prompt_annotate import (
    AnnotationsToStringNode,
    PromptAnnotateNode,
)

_EXAMPLE = (
    "masterpiece, |body:1girl, thin|, |face:blue eyes, smirk|, "
    "|body,hair:red hair|, |body:stands|, |background:outdoors, park|"
)
_EXAMPLE_CLEAN = (
    "masterpiece, 1girl, thin, blue eyes, smirk, red hair, stands, "
    "outdoors, park"
)


def test_prompt_annotate_node_preserves_raw_text() -> None:
    raw_text = "\nmasterpiece,  |face:blue eyes, smirk|  \n"

    _, clean_prompt, raw = PromptAnnotateNode().annotate(raw_text)

    assert PromptAnnotateNode.RETURN_TYPES == ("ANNOTATIONS", "STRING", "STRING")
    assert PromptAnnotateNode.RETURN_NAMES == ("annotations", "clean_prompt", "raw")
    assert clean_prompt != raw_text
    assert raw == raw_text


def test_example_clean_text_and_span_offsets() -> None:
    annotated = parse_annotated_prompt(_EXAMPLE)
    assert annotated.clean == _EXAMPLE_CLEAN
    assert len(annotated.spans) == 5
    for span in annotated.spans:
        assert annotated.clean[span.start : span.end] == span.text


def test_labels_and_segments() -> None:
    annotated = parse_annotated_prompt(_EXAMPLE)
    assert annotated.labels == ("all", "body", "face", "hair", "background")
    segments = annotated.segments_by_label()
    assert segments["body"] == "1girl, thin, red hair, stands"
    assert segments["face"] == "blue eyes, smirk"
    assert segments["hair"] == "red hair"
    assert segments["background"] == "outdoors, park"
    assert segments[DEFAULT_LABEL] == "masterpiece"


def test_plain_prompt_is_all_default() -> None:
    annotated = parse_annotated_prompt("masterpiece, 1girl, outdoors")
    assert annotated.clean == "masterpiece, 1girl, outdoors"
    assert annotated.spans == ()
    assert annotated.default_text == "masterpiece, 1girl, outdoors"
    assert annotated.labels == (DEFAULT_LABEL,)


def test_empty_text() -> None:
    annotated = parse_annotated_prompt("")
    assert annotated.clean == ""
    assert annotated.spans == ()
    assert annotated.labels == ()
    assert to_impact_wildcard(annotated) == "[LAB]"


def test_label_normalization_and_dedup() -> None:
    annotated = parse_annotated_prompt("| face , body ,face:smirk|")
    assert annotated.spans[0].labels == ("face", "body")


def test_empty_tag_dropped_with_separator_cleanup() -> None:
    annotated = parse_annotated_prompt("a, |face:|, b")
    assert annotated.clean == "a, b"
    assert annotated.spans == ()
    trailing = parse_annotated_prompt("a, |face:   |")
    assert trailing.clean == "a"
    leading = parse_annotated_prompt("|face:|, b")
    assert leading.clean == "b"


def test_whitespace_only_inner_is_empty_tag() -> None:
    annotated = parse_annotated_prompt("a |face:  | b")
    assert annotated.clean == "a b"


# ======================================================================
# Groups that meet with no separator                                     #
# ======================================================================


@pytest.mark.parametrize("gap", [" ", "", "\n", "   ", "\t\n "])
def test_adjacent_groups_get_a_comma_between_them(gap: str) -> None:
    """Two tags with nothing but whitespace between them are two tags
    of the prompt, not one phrase once the markup is gone."""
    annotated = parse_annotated_prompt(f"|face:blue eyes|{gap}|hand:gloves|")
    assert annotated.clean == "blue eyes, gloves"
    for span in annotated.spans:
        assert annotated.clean[span.start : span.end] == span.text


def test_adjacent_groups_keep_the_separators_already_there() -> None:
    assert parse_annotated_prompt("|face:x|, |hand:y|").clean == "x, y"
    assert parse_annotated_prompt("|face:x| and |hand:y|").clean == "x and y"
    assert parse_annotated_prompt("|face:x|; |hand:y|").clean == "x; y"


def test_adjacent_groups_with_their_own_separator_get_a_space() -> None:
    assert parse_annotated_prompt("|face:x,| |hand:y|").clean == "x, y"
    assert parse_annotated_prompt("|face:x| |hand:, y|").clean == "x , y"


def test_group_and_plain_text_keep_what_was_typed() -> None:
    """Only a group-to-group gap changes; whether a comma separates a
    group from the unmarked text is the author's to write."""
    annotated = parse_annotated_prompt("quality |face:x| |hand:y| outdoors")
    assert annotated.clean == "quality x, y outdoors"


def test_dropped_group_leaves_its_neighbours_comma_separated() -> None:
    annotated = parse_annotated_prompt("|face:x| |hand:y| |face:z|")
    assert prompt_for_labels(annotated, ["face"]) == "x, z"
    assert prompt_for_labels(annotated, ["hand"]) == "y"
    assert parse_annotated_prompt("|face:x| |hand:  | |face:z|").clean == "x, z"


def test_comma_between_groups_survives_the_markup_round_trip() -> None:
    raw = "|face:x| |hand:y|"
    annotated = parse_annotated_prompt(raw)
    markup = to_markup(annotated)
    assert markup == "|face: x|, |hand: y|"
    assert parse_annotated_prompt(markup).clean == "x, y"
    # The raw output stays exactly what was typed.
    assert annotated.raw == raw == annotation_string(annotated, "raw")


def test_unclosed_tag_raises_with_position() -> None:
    with pytest.raises(PromptAnnotateError, match="position 3"):
        parse_annotated_prompt("a, |face:blue eyes")


def test_stray_pipe_raises() -> None:
    with pytest.raises(PromptAnnotateError):
        parse_annotated_prompt("blue | eyes")


def test_missing_label_separator_raises() -> None:
    with pytest.raises(PromptAnnotateError, match="no ':'"):
        parse_annotated_prompt("|face blue eyes|")


def test_empty_label_raises() -> None:
    with pytest.raises(PromptAnnotateError, match="Empty label"):
        parse_annotated_prompt("|:smirk|")
    with pytest.raises(PromptAnnotateError, match="Empty label"):
        parse_annotated_prompt("|face, :smirk|")


def test_invalid_label_characters_raise() -> None:
    with pytest.raises(PromptAnnotateError, match="Invalid label"):
        parse_annotated_prompt("|my label:smirk|")
    with pytest.raises(PromptAnnotateError, match="Invalid label"):
        parse_annotated_prompt("|fa-ce:smirk|")


def test_impact_wildcard_format() -> None:
    wildcard = to_impact_wildcard(parse_annotated_prompt(_EXAMPLE))
    assert wildcard == "\n".join(
        [
            "[LAB]",
            "[ALL] masterpiece,",
            "[body] 1girl, thin, red hair, stands",
            "[face] blue eyes, smirk",
            "[hair] red hair",
            "[background] outdoors, park",
        ]
    )


def test_impact_wildcard_without_default_text() -> None:
    wildcard = to_impact_wildcard(parse_annotated_prompt("|face:smirk|"))
    assert wildcard == "[LAB]\n[face] smirk"


def test_impact_wildcard_starts_with_lab_header() -> None:
    # Impact Pack matches the header with a plain startswith, so the
    # output must not carry leading whitespace.
    wildcard = to_impact_wildcard(parse_annotated_prompt("x, |face:y|"))
    assert wildcard.startswith("[LAB]")


def test_explicit_all_tag_merges_with_unmarked_text() -> None:
    annotated = parse_annotated_prompt(
        "masterpiece, |all:detailed|, |face:smirk|"
    )
    segments = annotated.segments_by_label()
    assert segments["all"] == "masterpiece, detailed"


def test_segment_text_variants() -> None:
    annotated = parse_annotated_prompt(_EXAMPLE)
    assert segment_text(annotated, "face") == "blue eyes, smirk"
    assert segment_text(annotated, "face", include_common=True) == (
        "masterpiece, blue eyes, smirk"
    )
    assert segment_text(annotated, DEFAULT_LABEL) == "masterpiece"


def test_segment_text_unknown_label_raises() -> None:
    annotated = parse_annotated_prompt(_EXAMPLE)
    with pytest.raises(ValueError, match="available labels"):
        segment_text(annotated, "paws")


# ======================================================================
# prompt_for_labels (core/prompt_annotator.py)                          #
# ======================================================================


def test_prompt_for_one_label_keeps_unmarked_text() -> None:
    annotated = parse_annotated_prompt(_EXAMPLE)
    assert prompt_for_labels(annotated, ["face"]) == (
        "masterpiece, blue eyes, smirk"
    )


def test_prompt_for_several_labels_joins_their_parts() -> None:
    annotated = parse_annotated_prompt(_EXAMPLE)
    assert prompt_for_labels(annotated, ["body", "hair"]) == (
        "masterpiece, 1girl, thin, red hair, stands"
    )
    # The label order does not matter: the parts keep prompt order.
    assert prompt_for_labels(annotated, ["hair", "body"]) == (
        "masterpiece, 1girl, thin, red hair, stands"
    )


def test_prompt_for_labels_keeps_prompt_order_of_unmarked_text() -> None:
    """Unlabelled text always stays, at its place in the prompt."""
    annotated = parse_annotated_prompt("A, |face: F|, B, |hand: H|, C")
    assert prompt_for_labels(annotated, ["face"]) == "A, F, B, C"
    assert prompt_for_labels(annotated, ["hand"]) == "A, B, H, C"
    assert prompt_for_labels(annotated, ["hand", "face"]) == "A, F, B, H, C"


def test_prompt_for_labels_all_labels_is_the_clean_prompt() -> None:
    annotated = parse_annotated_prompt(_EXAMPLE)
    all_labels = [label for label in annotated.labels if label != DEFAULT_LABEL]
    assert prompt_for_labels(annotated, all_labels) == _EXAMPLE_CLEAN


def test_prompt_for_the_all_label_is_the_whole_prompt() -> None:
    """`all` on a segment asks for everything, every group included —
    with or without other labels, with or without unmarked text."""
    annotated = parse_annotated_prompt(_EXAMPLE)
    assert prompt_for_labels(annotated, [DEFAULT_LABEL]) == _EXAMPLE_CLEAN
    assert prompt_for_labels(annotated, ["all", "face"]) == _EXAMPLE_CLEAN
    bare = parse_annotated_prompt("|face:x| |hand:y|")
    assert prompt_for_labels(bare, ["all"]) == "x, y"
    assert prompt_for_labels(bare, ["nose"]) == ""


def test_prompt_for_unknown_label_is_the_unmarked_text() -> None:
    annotated = parse_annotated_prompt(_EXAMPLE)
    assert prompt_for_labels(annotated, ["nose"]) == "masterpiece"


def test_prompt_for_labels_without_unmarked_text() -> None:
    annotated = parse_annotated_prompt("|face: F|, |hand: H|")
    assert prompt_for_labels(annotated, ["hand"]) == "H"
    assert prompt_for_labels(annotated, ["nose"]) == ""


def test_prompt_for_labels_ignores_empty_labels() -> None:
    annotated = parse_annotated_prompt(_EXAMPLE)
    assert prompt_for_labels(annotated, ["", " "]) == "masterpiece"
    assert prompt_for_labels(annotated, []) == "masterpiece"


def test_prompt_for_labels_shared_span_survives_with_one_label() -> None:
    """A span carrying several labels stays as long as one is kept."""
    annotated = parse_annotated_prompt("|body,hair:red hair|, |face:eyes|")
    assert prompt_for_labels(annotated, ["hair"]) == "red hair"
    assert prompt_for_labels(annotated, ["face"]) == "eyes"


def test_prompt_for_labels_repeated_label_keeps_prompt_order() -> None:
    annotated = parse_annotated_prompt("|face:eyes|, x, |face:mouth|, y")
    assert prompt_for_labels(annotated, ["face"]) == "eyes, x, mouth, y"


def test_labels_text_variants() -> None:
    annotated = parse_annotated_prompt(_EXAMPLE)
    assert labels_text(annotated) == "body, face, hair, background"
    assert labels_text(annotated, include_common=True) == (
        "all, body, face, hair, background"
    )


def test_labels_text_without_regions() -> None:
    plain = parse_annotated_prompt("masterpiece, 1girl, outdoors")
    assert labels_text(plain) == ""
    assert labels_text(plain, include_common=True) == DEFAULT_LABEL
    assert labels_text(parse_annotated_prompt("")) == ""


def test_to_markup_round_trip() -> None:
    for markup in (
        _EXAMPLE,
        "masterpiece, 1girl, outdoors",
        "",
        "|face:x|, |body:y|",
        "a, |face:x|, shared, |body:y|, b",
        "|body,hair:red hair|",
    ):
        annotated = parse_annotated_prompt(markup)
        reparse = parse_annotated_prompt(to_markup(annotated))
        assert reparse.clean == annotated.clean, markup
        assert reparse.spans == annotated.spans, markup
        assert reparse.segments_by_label() == annotated.segments_by_label()


def test_edit_segment_prepend_and_append() -> None:
    annotated = parse_annotated_prompt(_EXAMPLE)
    prepended = edit_segment(annotated, "face", "prepend", "detailed eyes")
    assert segment_text(prepended, "face") == "detailed eyes, blue eyes, smirk"
    assert len(prepended.spans) == len(annotated.spans)
    # Multi-span label: prepend goes to the first span, append to the last.
    solo = edit_segment(annotated, "body", "prepend", "solo")
    assert segment_text(solo, "body") == "solo, 1girl, thin, red hair, stands"
    pose = edit_segment(annotated, "body", "append", "standing pose")
    assert segment_text(pose, "body") == (
        "1girl, thin, red hair, stands, standing pose"
    )


def test_edit_segment_remove() -> None:
    annotated = parse_annotated_prompt(_EXAMPLE)
    edited = edit_segment(annotated, "face", "remove", "smirk")
    assert segment_text(edited, "face") == "blue eyes"
    assert edited.clean == (
        "masterpiece, 1girl, thin, blue eyes, red hair, stands, "
        "outdoors, park"
    )


def test_edit_segment_remove_emptying_shared_span() -> None:
    annotated = parse_annotated_prompt(_EXAMPLE)
    # |body,hair:red hair| is shared: emptying it drops the span, so
    # body loses the text too and the hair label disappears.
    edited = edit_segment(annotated, "hair", "remove", "red hair")
    assert edited.labels == ("all", "body", "face", "background")
    assert segment_text(edited, "body") == "1girl, thin, stands"


def test_edit_segment_remove_no_match_is_noop() -> None:
    annotated = parse_annotated_prompt(_EXAMPLE)
    assert edit_segment(annotated, "face", "remove", "freckles") is annotated


def test_edit_segment_all_label_edits_common_part_in_place() -> None:
    annotated = parse_annotated_prompt(_EXAMPLE)
    prepended = edit_segment(annotated, DEFAULT_LABEL, "prepend", "best")
    assert segment_text(prepended, DEFAULT_LABEL) == "best, masterpiece"
    assert prepended.clean.startswith("best, masterpiece")
    assert len(prepended.spans) == len(annotated.spans)
    removed = edit_segment(prepended, DEFAULT_LABEL, "remove", "masterpiece")
    assert segment_text(removed, DEFAULT_LABEL) == "best"


def test_edit_segment_all_label_interior_plain() -> None:
    annotated = parse_annotated_prompt("a, |face:x|, shared, |body:y|, b")
    appended = edit_segment(annotated, DEFAULT_LABEL, "append", "common")
    assert segment_text(appended, DEFAULT_LABEL) == "a, shared, b, common"
    prepended = edit_segment(annotated, DEFAULT_LABEL, "prepend", "common")
    assert segment_text(prepended, DEFAULT_LABEL) == "common, a, shared, b"


def test_edit_segment_empty_text_is_noop() -> None:
    annotated = parse_annotated_prompt(_EXAMPLE)
    for mode in ("prepend", "append", "remove", "new"):
        assert edit_segment(annotated, "face", mode, "   ") is annotated


def test_edit_segment_errors() -> None:
    annotated = parse_annotated_prompt(_EXAMPLE)
    with pytest.raises(ValueError, match="available labels"):
        edit_segment(annotated, "paws", "prepend", "fur")
    with pytest.raises(ValueError, match="Unknown edit mode"):
        edit_segment(annotated, "face", "replace", "x")


def test_edit_segment_new_mode() -> None:
    annotated = parse_annotated_prompt(_EXAMPLE)
    edited = edit_segment(
        annotated, "hands, weapon", "new", "delicate fingers"
    )
    assert edited.spans[-1].labels == ("hands", "weapon")
    assert edited.spans[-1].text == "delicate fingers"
    assert segment_text(edited, "hands") == "delicate fingers"
    assert segment_text(edited, "weapon") == "delicate fingers"
    assert edited.clean == _EXAMPLE_CLEAN + ", delicate fingers"


def test_edit_segment_new_mode_empty_annotation() -> None:
    edited = edit_segment(parse_annotated_prompt(""), "face", "new", "smirk")
    assert to_markup(edited) == "|face: smirk|"
    assert edited.clean == "smirk"


def test_edit_segment_new_mode_existing_label_raises() -> None:
    annotated = parse_annotated_prompt(_EXAMPLE)
    with pytest.raises(ValueError, match="already exist"):
        edit_segment(annotated, "face", "new", "freckles")
    with pytest.raises(ValueError, match="already exist"):
        edit_segment(annotated, "hands, face", "new", "freckles")


def test_edit_segment_delete_mode() -> None:
    annotated = parse_annotated_prompt(_EXAMPLE)
    edited = edit_segment(annotated, "face, background", "delete", "")
    assert edited.labels == ("all", "body", "hair")
    assert edited.clean == "masterpiece, 1girl, thin, red hair, stands"


def test_edit_segment_delete_keeps_shared_span_text() -> None:
    annotated = parse_annotated_prompt(_EXAMPLE)
    # |body,hair: red hair| loses only the hair label; body keeps the text.
    edited = edit_segment(annotated, "hair", "delete", "")
    assert edited.labels == ("all", "body", "face", "background")
    assert segment_text(edited, "body") == "1girl, thin, red hair, stands"


def test_edit_segment_delete_all_label() -> None:
    annotated = parse_annotated_prompt(_EXAMPLE)
    edited = edit_segment(annotated, DEFAULT_LABEL, "delete", "")
    assert DEFAULT_LABEL not in edited.segments_by_label()
    assert edited.clean == (
        "1girl, thin, blue eyes, smirk, red hair, stands, outdoors, park"
    )
    interior = parse_annotated_prompt("a, |face:x|, shared, |body:y|, b")
    assert edit_segment(interior, DEFAULT_LABEL, "delete", "").clean == "x, y"


def test_edit_segment_multiple_labels() -> None:
    annotated = parse_annotated_prompt(_EXAMPLE)
    appended = edit_segment(
        annotated, "face, background", "append", "detail"
    )
    assert segment_text(appended, "face") == "blue eyes, smirk, detail"
    assert segment_text(appended, "background") == "outdoors, park, detail"
    removed = edit_segment(
        annotated, "face, background", "remove", "smirk, park"
    )
    assert segment_text(removed, "face") == "blue eyes"
    assert segment_text(removed, "background") == "outdoors"


def test_edit_segment_label_list_validation() -> None:
    annotated = parse_annotated_prompt(_EXAMPLE)
    with pytest.raises(ValueError, match="Invalid label"):
        edit_segment(annotated, "my label", "new", "x")
    with pytest.raises(ValueError, match="must not be empty"):
        edit_segment(annotated, " , ", "append", "x")
    with pytest.raises(ValueError, match="available labels"):
        edit_segment(annotated, "paws, face", "prepend", "fur")


def test_raw_is_preserved() -> None:
    annotated: AnnotatedPrompt = parse_annotated_prompt(_EXAMPLE)
    assert annotated.raw == _EXAMPLE


# ------------------------------------------------------------------ #
# annotation_string (core/prompt_annotator.py)                        #
# ------------------------------------------------------------------ #


def test_annotation_string_clean_mode() -> None:
    annotated = parse_annotated_prompt(_EXAMPLE)
    assert annotation_string(annotated, "clean") == annotated.clean


def test_annotation_string_raw_mode() -> None:
    annotated = parse_annotated_prompt(_EXAMPLE)
    assert annotation_string(annotated, "raw") == annotated.raw


def test_annotation_string_default_is_clean() -> None:
    annotated = parse_annotated_prompt(_EXAMPLE)
    # No mode argument — should default to "clean"
    assert annotation_string(annotated) == annotated.clean


def test_annotation_string_empty_prompt_clean() -> None:
    annotated = parse_annotated_prompt("")
    assert annotation_string(annotated, "clean") == ""


def test_annotation_string_empty_prompt_raw() -> None:
    annotated = parse_annotated_prompt("")
    assert annotation_string(annotated, "raw") == ""


def test_annotation_string_unknown_mode_raises() -> None:
    annotated = parse_annotated_prompt(_EXAMPLE)
    with pytest.raises(ValueError, match="Unknown mode"):
        annotation_string(annotated, "bogus")


# ------------------------------------------------------------------ #
# AnnotationsToStringNode (nodes/prompt_annotate.py)                  #
# ------------------------------------------------------------------ #


def test_annotations_to_string_node_clean() -> None:
    node = AnnotationsToStringNode()
    annotated = parse_annotated_prompt(_EXAMPLE)
    (result,) = node.convert(annotated, "clean")
    assert result == _EXAMPLE_CLEAN


def test_annotations_to_string_node_raw() -> None:
    node = AnnotationsToStringNode()
    annotated = parse_annotated_prompt(_EXAMPLE)
    (result,) = node.convert(annotated, "raw")
    assert result == _EXAMPLE


def test_annotations_to_string_node_default_mode() -> None:
    node = AnnotationsToStringNode()
    annotated = parse_annotated_prompt(_EXAMPLE)
    # Default mode is "clean"
    (result,) = node.convert(annotated)
    assert result == _EXAMPLE_CLEAN


def test_annotations_to_string_node_non_annotations_raises() -> None:
    node = AnnotationsToStringNode()
    with pytest.raises(ValueError, match="Expected an ANNOTATIONS output"):
        node.convert("not annotations")
