"""Compare the two-step training preprocessing with the single-pass method."""

import argparse
import csv
import importlib.util
from pathlib import Path
from statistics import median
from time import perf_counter
import tracemalloc

import numpy as np
from sql_tokenizer import SQLTokenizer


def preprocess(queries, combined, tokenizer_class=SQLTokenizer):
    tokenizer = tokenizer_class()
    if combined:
        sequences = tokenizer.fit_transform(queries)
    else:
        tokenizer.fit_on_texts(queries)
        sequences = tokenizer.texts_to_sequences(queries)
    return sequences, tokenizer.token_index


def measure(queries, combined, tokenizer_class):
    start = perf_counter()
    preprocess(queries, combined, tokenizer_class)
    return perf_counter() - start


def load_original(path):
    """Load the unchanged tokenizer from a separate repository copy."""
    spec = importlib.util.spec_from_file_location("original_tokenizer", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.SQLTokenizer


def peak_memory(queries, combined, tokenizer_class):
    tracemalloc.start()
    try:
        preprocess(queries, combined, tokenizer_class)
        return tracemalloc.get_traced_memory()[1] / (1024 ** 2)
    finally:
        tracemalloc.stop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", type=Path,
        default=Path(__file__).resolve().parents[1] / "dataset/sqli_dataset2.csv",
    )
    parser.add_argument(
        "--baseline", type=Path,
        help="Path to the unchanged original sql_tokenizer.py (optional)",
    )
    args = parser.parse_args()
    baseline = load_original(args.baseline) if args.baseline else SQLTokenizer
    print("Baseline:", "original source file" if args.baseline else "two-step method")
    with args.dataset.open(encoding="utf-8", newline="") as file:
        queries = [row["Query"] for row in csv.DictReader(file)]

    original, original_vocab = preprocess(queries, combined=False, tokenizer_class=baseline)
    optimized, optimized_vocab = preprocess(queries, combined=True)
    assert original_vocab == optimized_vocab
    np.testing.assert_array_equal(original, optimized)
    assert original.dtype == optimized.dtype
    print(f"Queries: {len(queries):,}")
    print(f"Vocabulary entries: {len(original_vocab):,}")
    print(f"Sequence shape: {original.shape}")
    print("Vocabulary and sequence equivalence: PASS")

    # Warm-up above; alternate the measurement order to reduce order bias.
    before, after = [], []
    for run in range(5):
        if run % 2 == 0:
            before.append(measure(queries, False, baseline))
            after.append(measure(queries, True, SQLTokenizer))
        else:
            after.append(measure(queries, True, SQLTokenizer))
            before.append(measure(queries, False, baseline))
    old, new = median(before), median(after)
    print("Median of 5 runs (preprocessing only):")
    print(f"Original two-step method: {old:.4f} s")
    print(f"Optimized single-pass method: {new:.4f} s")
    print(f"Runtime reduction: {(old - new) / old * 100:.2f}%")
    print(f"Tokenization calls: {2 * len(queries):,} -> {len(queries):,}")
    # Measure allocations separately so tracing does not affect the timings.
    print(f"Original traced peak: {peak_memory(queries, False, baseline):.2f} MiB")
    print(f"Optimized traced peak: {peak_memory(queries, True, SQLTokenizer):.2f} MiB")


if __name__ == "__main__":
    main()
