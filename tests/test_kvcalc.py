"""KV size, GGUF shape, and catalog saves. Does not start modelctl or a model."""
import json
from pathlib import Path

import pytest

from modelctl import kvcalc

RANK_NAMES = {"coder-next", "qwen36", "qwen27", "qwen"}


def test_coder_next_q8_window_is_3264_mib():
    elements = 12 * 2 * 256
    nbytes = kvcalc.kv_bytes(elements, elements, 262144, 1, "q8_0", "q8_0")
    assert nbytes == 262144 * 13056
    assert kvcalc.kv_mib(nbytes) == 3264


def test_dense_fit_marks_the_163840_window_tight_and_the_131072_window_ok():
    wide = kvcalc.card_fit(13592, 64, 60, 3060)
    assert wide["kind"] == "tight"
    assert wide["weight_mib"] == 13592 * 60 / 64
    assert wide["total_mib"] == 13592 * 60 / 64 + 3060
    assert wide["free_mib"] < kvcalc.HEADROOM_MIB
    current = kvcalc.card_fit(13592, 64, 60, 2448)
    assert current["kind"] == "ok"
    assert current["free_mib"] > kvcalc.HEADROOM_MIB
    over = kvcalc.card_fit(16000, 64, 64, 1000)
    assert over["kind"] == "overflow" and over["free_mib"] < 0
    assert kvcalc.card_fit(11000, 48, 40, 3264, experts_on_cpu=True)["kind"] == "unknown"
    assert kvcalc.card_fit(11000, 48, 40, 20000, experts_on_cpu=True)["kind"] == "overflow"
    assert kvcalc.card_fit(None, 64, 60, 2448)["kind"] == "unknown"


def test_qwen27_q4_window_is_3060_mib():
    elements = 17 * 4 * 256
    nbytes = kvcalc.kv_bytes(elements, elements, 163840, 1, "q4_0", "q4_0")
    assert nbytes == 19584 * 163840
    assert kvcalc.kv_mib(nbytes) == 3060


def test_layer_count_matches_llama_cpp():
    assert kvcalc.kv_layer_count(65, 1, 4, None, "qwen35") == (17, 4)
    assert kvcalc.kv_layer_count(48, 0, 4, None, "qwen3next") == (12, 4)
    assert kvcalc.kv_layer_count(40, 0, 4, None, "qwen35moe") == (10, 4)
    assert kvcalc.kv_layer_count(32, 0, 4, None, "qwen35") == (8, 4)
    assert kvcalc.kv_layer_count(28, 0, None, None, "qwen3vl") == (28, None)
    assert kvcalc.kv_layer_count(18, 0, None, None, "paddleocr") == (18, None)
    assert kvcalc.kv_layer_count(48, 0, None, None, "qwen3next") == (12, 4)


def test_trunk_recurrent_array_still_counts_nextn():
    flags = [(i + 1) % 4 != 0 for i in range(64)]
    found = {
        "general.architecture": "qwen35",
        "qwen35.block_count": 65,
        "qwen35.context_length": 262144,
        "qwen35.attention.head_count_kv": 4,
        "qwen35.attention.key_length": 256,
        "qwen35.attention.value_length": 256,
        "qwen35.nextn_predict_layers": 1,
        "qwen35.full_attention_interval": 4,
        "qwen35.attention.recurrent_layers": flags,
    }
    shape = kvcalc.shape_from_keys(found)
    assert shape["n_kv_layers"] == 17
    assert shape["kv_rule"] == "array"
    assert shape["k_elements"] == 17 * 4 * 256


def test_set_flag_does_not_add_a_new_flag():
    argv = ["llama", "-c", "1024"]
    kvcalc.set_flag(argv, "-c", "2048")
    assert argv == ["llama", "-c", "2048"]
    with pytest.raises(kvcalc.SettingsError):
        kvcalc.set_flag(argv, "--cache-type-k", "q8_0")


