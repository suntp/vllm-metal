# SPDX-License-Identifier: Apache-2.0
from vllm_metal.v1.qwen4_mtp_policy import SuffixHistory


def test_copy_is_bounded_and_does_not_overlap_the_matching_suffix():
    phrase = list(range(12))
    history = phrase + [123, 456, 789] + phrase
    lookup = SuffixHistory()
    assert not lookup.propose(history[:-1], 2, 1)
    assert lookup.propose(history, 2, 1) == [123, 456]
    assert SuffixHistory().propose(history, 15, 1) == [123, 456, 789]
    assert not SuffixHistory().propose(history, 1, 1)
    assert not SuffixHistory().propose(phrase + phrase, 7, 1)


def test_corpus_scopes_and_evicts_whole_outputs_without_losing_newer_matches():
    from vllm_metal.v1.qwen4_mtp_policy import OutputCorpus

    corpus = OutputCorpus(30)
    prefix = list(range(12))
    corpus.add("one", prefix + [13, 14, 15])
    assert not corpus.propose("two", prefix, 2)
    assert corpus.propose("one", prefix, 2) == [13, 14]
    corpus.add("one", prefix + [16, 17, 18])
    corpus.add("two", prefix + [19, 20, 21])
    assert corpus.propose("one", prefix, 3) == [16, 17, 18]
    assert not corpus.propose("one", prefix[1:] + [13], 2)
    limited = OutputCorpus(100, max_requests=1)
    limited.add("one", prefix + [13, 14])
    limited.add("two", prefix + [15, 16])
    assert not limited.propose("one", prefix, 2)
    assert limited.propose("two", prefix, 2) == [15, 16]
    corpus.clear()
    assert not corpus.propose("two", prefix, 3)


def test_startup_copy_requires_a_unique_prompt_source():
    history = list(range(32)) + list(range(7))
    lookup = SuffixHistory()
    assert lookup.startup_match(history, 7, 15) == 7
    assert lookup.startup_match(history + [7], 8, 15) == 8
    assert not lookup.startup_match(history, 7, 1)
    assert not lookup.startup_match(history + history, 7, 15)
    assert not lookup.startup_match(history, 5, 15)
