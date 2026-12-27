from ragtrace.chunk import chunk_text


def test_overlap_and_provenance():
    chunks = chunk_text("a b c d e f g", "x.txt", size=4, overlap=2)
    assert [c["text"] for c in chunks] == ["a b c d", "c d e f", "e f g"]
    assert chunks[-1]["end_word"] == 7
    assert all(c["source"] == "x.txt" for c in chunks)


def test_empty():
    assert chunk_text("", "x.txt") == []
