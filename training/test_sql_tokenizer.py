from unittest.mock import patch

import numpy as np
import pytest
from sql_tokenizer import SQLTokenizer


@pytest.mark.parametrize("max_words,max_len", [(10000, 100), (5, 4), (0, 1)])
def test_fit_transform_matches_separate_steps(max_words, max_len):
    queries = [
        "SELECT name FROM students WHERE id = 3;",
        "select name from students where id = 3;",
        "INSERT INTO courses VALUES ('Math', 2);",
        "",
        "SELECT  name, grade FROM students;",
    ]
    original = SQLTokenizer(max_words=max_words, max_len=max_len)
    original.fit_on_texts(queries)
    expected = original.texts_to_sequences(queries)

    optimized = SQLTokenizer(max_words=max_words, max_len=max_len)
    actual = optimized.fit_transform(queries)

    assert optimized.token_index == original.token_index
    np.testing.assert_array_equal(actual, expected)
    assert actual.dtype == expected.dtype


def test_fit_transform_tokenizes_each_query_once():
    queries = ["SELECT name FROM students;", "SELECT grade FROM students;"]
    tokenizer = SQLTokenizer()
    with patch.object(tokenizer, "tokenize", wraps=tokenizer.tokenize) as tokenize:
        tokenizer.fit_transform(iter(queries))
    assert tokenize.call_count == len(queries)


def test_fit_transform_empty_batch():
    tokenizer = SQLTokenizer(max_len=4)
    tokenizer.fit_on_texts(["SELECT name"])
    result = tokenizer.fit_transform([])
    assert tokenizer.token_index == {}
    assert result.shape == (0, 4)


def test_fit_transform_preserves_padding_and_vocabulary():
    tokenizer = SQLTokenizer(max_words=3, max_len=2)
    result = tokenizer.fit_transform(["B A", "C", "", "A B C"])
    assert tokenizer.token_index == {" ": 1, "a": 2, "b": 3}
    np.testing.assert_array_equal(result, [[1, 2], [0, 0], [0, 0], [1, 0]])
