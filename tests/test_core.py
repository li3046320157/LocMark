from collections import OrderedDict

import torch

from models.codec_net import HolographicDecoder, HolographicEncoder
from evaluators.audit import detection_metrics
from utils.attacks import apply_attack_, restore_parameters
from utils.metrics import binomial_tail, wilson_interval
from watermark.layout import build_layout, extract_patches
from watermark.payload import payloads_for_slots


def _parameters():
    return OrderedDict(
        [
            ("blocks.0.attn.qkv.weight", torch.nn.Parameter(torch.ones(96, 80))),
            ("blocks.0.mlp.fc1.weight", torch.nn.Parameter(torch.ones(128, 80))),
        ]
    )


def test_layout_and_payload_are_keyed_and_deterministic():
    parameters = _parameters()
    first = build_layout(parameters, b"a" * 32, "test-model", 16)
    repeated = build_layout(parameters, b"a" * 32, "test-model", 16)
    other = build_layout(parameters, b"b" * 32, "test-model", 16)
    assert first == repeated
    assert [(slot.row, slot.col) for slot in first] != [(slot.row, slot.col) for slot in other]
    payloads = payloads_for_slots(b"a" * 32, first, 64, torch.device("cpu"))
    assert payloads.shape == (2, 64)
    assert not torch.equal(payloads[0], payloads[1])


def test_codec_shapes():
    encoder = HolographicEncoder(64, 8, 32)
    decoder = HolographicDecoder(64, 8, 32)
    payloads = torch.randint(0, 2, (4, 64)).float()
    slots = torch.tensor([0, 1, 2, 3])
    patches = encoder(payloads, slots)
    bits, locations = decoder(patches)
    assert patches.shape == (4, 1, 32, 32)
    assert bits.shape == (4, 64)
    assert locations.shape == (4, 8)


def test_targeted_erase_is_restored():
    parameters = _parameters()
    slots = build_layout(parameters, b"a" * 32, "test-model", 16)
    original = extract_patches(parameters, slots).clone()
    with restore_parameters(parameters):
        apply_attack_(parameters, slots, "targeted_erase", 1.0)
        assert torch.count_nonzero(extract_patches(parameters, slots)) == 0
    assert torch.equal(extract_patches(parameters, slots), original)


def test_single_slot_attack_only_touches_requested_patch():
    parameters = _parameters()
    slots = build_layout(parameters, b"a" * 32, "test-model", 16)
    original = extract_patches(parameters, slots).clone()
    with restore_parameters(parameters):
        apply_attack_(parameters, slots, "slot_erase", 1.0, target_slot_ids=[0])
        attacked = extract_patches(parameters, slots)
        assert torch.count_nonzero(attacked[0]) == 0
        assert torch.equal(attacked[1], original[1])
    assert torch.equal(extract_patches(parameters, slots), original)


def test_structured_pruning_supports_rectangular_parameters():
    for attack_name in ("structured_row_pruning", "structured_col_pruning"):
        parameters = OrderedDict(
            [("weight", torch.nn.Parameter(torch.arange(35, dtype=torch.float32).reshape(5, 7)))]
        )
        apply_attack_(
            parameters,
            [],
            attack_name,
            0.5,
            global_parameters=parameters,
        )
        assert parameters["weight"].shape == (5, 7)
        assert torch.isfinite(parameters["weight"]).all()


def test_traceability_metrics_use_ground_truth_targets():
    parameters = _parameters()
    slots = build_layout(parameters, b"a" * 32, "test-model", 16)
    rows = [
        {"slot_id": 0, "authenticated": False},
        {"slot_id": 1, "authenticated": True},
    ]
    metrics = detection_metrics(rows, slots, [0])
    assert metrics["slot_precision"] == 1.0
    assert metrics["slot_recall"] == 1.0
    assert metrics["false_positive_rate"] == 0.0


def test_statistics_are_bounded():
    lower, upper = wilson_interval(90, 100)
    assert 0 <= lower < 0.9 < upper <= 1
    assert 0 <= binomial_tail(90, 100) < 1e-10
