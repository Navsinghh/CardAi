def test_pieces_are_sentences_list_items_and_table_rows():
    from app.rag import pieces

    text = """## 3. Mandatory declines
A request must be declined. Where any apply:
- The debt-burden ratio would exceed 55%.
| Charge | Amount |
| --- | --- |
| Cash advance | 2.5% of amount |
Fees reversed need approval and are
capped at two per year."""
    assert pieces(text) == [
        "A request must be declined.",
        "Where any apply:",
        "- The debt-burden ratio would exceed 55%.",
        "| Charge | Amount |",
        "| Cash advance | 2.5% of amount |",
        "Fees reversed need approval and are capped at two per year.",  # wrapped lines joined
    ]


def test_semantic_groups_cut_where_the_meaning_shifts(monkeypatch):
    from app.config import settings
    from app.rag import semantic_groups

    monkeypatch.setattr(settings, "semantic_min_words", 3)
    units = ["fees are one two", "fees are three four", "disputes are five six", "disputes are seven eight"]
    fee, dispute = [1.0, 0.0], [0.0, 1.0]  # the topic changes between the 2nd and 3rd pieces
    groups = semantic_groups(units, [fee, fee, dispute, dispute])
    assert groups == [units[:2], units[2:]]
    # a chunk is never shorter than the minimum: a short tail joins the chunk before it
    monkeypatch.setattr(settings, "semantic_min_words", 9)
    assert semantic_groups(units, [fee, fee, dispute, dispute]) == [units]
