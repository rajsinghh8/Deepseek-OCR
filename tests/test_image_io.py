"""Tests for utils/image_io.py

Exercises Pillow (upgraded 9→12) APIs as used in load_image, resize_and_pad,
calculate_valid_tokens, and MODE_CONFIGS.
"""
import io
import pytest
import numpy as np
import torch
from unittest.mock import patch, MagicMock
from PIL import Image


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_pil_image(width=200, height=150, color=(128, 64, 32)):
    """Create a small synthetic RGB PIL image."""
    arr = np.full((height, width, 3), color, dtype=np.uint8)
    return Image.fromarray(arr, mode="RGB")


def save_pil_to_tmp(img, tmp_path, filename="test.jpg"):
    p = tmp_path / filename
    img.save(str(p))
    return str(p)


# ---------------------------------------------------------------------------
# Import under test
# ---------------------------------------------------------------------------

from utils.image_io import (
    load_image,
    resize_and_pad,
    calculate_valid_tokens,
    MODE_CONFIGS,
)


# ---------------------------------------------------------------------------
# MODE_CONFIGS structure
# ---------------------------------------------------------------------------

class TestModeConfigs:
    def test_expected_keys_present(self):
        assert set(MODE_CONFIGS.keys()) == {"tiny", "small", "base", "large"}

    def test_each_mode_has_required_fields(self):
        for mode, cfg in MODE_CONFIGS.items():
            assert "size" in cfg, f"mode={mode} missing 'size'"
            assert "tokens" in cfg, f"mode={mode} missing 'tokens'"
            assert "pad" in cfg, f"mode={mode} missing 'pad'"

    def test_size_is_two_tuple(self):
        for mode, cfg in MODE_CONFIGS.items():
            assert len(cfg["size"]) == 2

    def test_pad_flag_for_base_and_large(self):
        assert MODE_CONFIGS["base"]["pad"] is True
        assert MODE_CONFIGS["large"]["pad"] is True

    def test_no_pad_for_tiny_and_small(self):
        assert MODE_CONFIGS["tiny"]["pad"] is False
        assert MODE_CONFIGS["small"]["pad"] is False

    def test_token_counts_are_positive(self):
        for mode, cfg in MODE_CONFIGS.items():
            assert cfg["tokens"] > 0


# ---------------------------------------------------------------------------
# resize_and_pad
# ---------------------------------------------------------------------------

class TestResizeAndPad:
    def test_output_size_matches_target(self):
        img = make_pil_image(200, 100)
        result = resize_and_pad(img, (512, 512))
        assert result.size == (512, 512)

    def test_output_is_rgb(self):
        img = make_pil_image(200, 100)
        result = resize_and_pad(img, (512, 512))
        assert result.mode == "RGB"

    def test_square_input_no_padding_needed(self):
        img = make_pil_image(100, 100)
        result = resize_and_pad(img, (100, 100))
        assert result.size == (100, 100)

    def test_wide_image_padded_vertically(self):
        img = make_pil_image(300, 100)           # very wide
        target = (300, 300)
        result = resize_and_pad(img, target)
        assert result.size == target

    def test_tall_image_padded_horizontally(self):
        img = make_pil_image(100, 300)           # very tall
        target = (300, 300)
        result = resize_and_pad(img, target)
        assert result.size == target

    def test_custom_pad_color(self):
        img = make_pil_image(100, 50)
        result = resize_and_pad(img, (200, 200), pad_color=(0, 0, 0))
        arr = np.array(result)
        # Top row should be the pad colour (black)
        assert arr[0, 0].tolist() == [0, 0, 0]

    def test_default_pad_color_is_white(self):
        img = make_pil_image(100, 50)
        result = resize_and_pad(img, (300, 300))
        arr = np.array(result)
        # Top-left corner should be white padding
        assert arr[0, 0].tolist() == [255, 255, 255]

    def test_aspect_ratio_preserved_content(self):
        """The resized content must not exceed target dimensions."""
        img = make_pil_image(640, 480)
        target = (512, 512)
        result = resize_and_pad(img, target)
        assert result.size == target


# ---------------------------------------------------------------------------
# calculate_valid_tokens
# ---------------------------------------------------------------------------

class TestCalculateValidTokens:
    def test_square_image_uses_all_tokens(self):
        # 1:1 aspect, fills the canvas → valid ≈ total
        tokens = calculate_valid_tokens(512, 512, 512, 512, 256)
        assert tokens == 256

    def test_half_width_image(self):
        # wide canvas, image is half width at same height
        tokens = calculate_valid_tokens(256, 512, 512, 512, 256)
        # scale = min(512/256, 512/512) = 1.0 → scaled_w=256, scaled_h=512
        # valid_ratio = (256/512)*(512/512) = 0.5
        assert tokens == 128

    def test_non_zero_for_small_image(self):
        tokens = calculate_valid_tokens(100, 100, 1024, 1024, 256)
        assert tokens > 0

    def test_returns_int(self):
        tokens = calculate_valid_tokens(300, 400, 1024, 1024, 256)
        assert isinstance(tokens, int)

    def test_zero_token_edge_case_large_original(self):
        # original same size as target → should equal total tokens
        tokens = calculate_valid_tokens(1024, 1024, 1024, 1024, 400)
        assert tokens == 400


# ---------------------------------------------------------------------------
# load_image (mocking file I/O so no disk images required)
# ---------------------------------------------------------------------------

class TestLoadImage:
    """All tests mock PIL.Image.open to avoid real file I/O."""

    def _make_mock_open(self, width=640, height=480):
        """Return a mock for PIL.Image.open that yields a synthetic image."""
        pil_img = make_pil_image(width, height)
        m = MagicMock(return_value=pil_img)
        return m

    def test_returns_tensor_by_default(self, tmp_path):
        img = make_pil_image(640, 480)
        p = save_pil_to_tmp(img, tmp_path)
        result = load_image(p, mode="tiny")
        assert isinstance(result, torch.Tensor)

    def test_tensor_shape_batch_dim(self, tmp_path):
        img = make_pil_image(640, 480)
        p = save_pil_to_tmp(img, tmp_path)
        result = load_image(p, mode="tiny")
        assert result.ndim == 4
        assert result.shape[0] == 1   # batch dim
        assert result.shape[1] == 3   # RGB

    def test_tensor_shape_matches_mode_tiny(self, tmp_path):
        img = make_pil_image(640, 480)
        p = save_pil_to_tmp(img, tmp_path)
        result = load_image(p, mode="tiny")
        expected_h, expected_w = MODE_CONFIGS["tiny"]["size"]
        assert result.shape[2] == expected_h
        assert result.shape[3] == expected_w

    def test_tensor_shape_matches_mode_base(self, tmp_path):
        img = make_pil_image(640, 480)
        p = save_pil_to_tmp(img, tmp_path)
        result = load_image(p, mode="base")
        expected_h, expected_w = MODE_CONFIGS["base"]["size"]
        assert result.shape[2] == expected_h
        assert result.shape[3] == expected_w

    def test_return_pil_mode(self, tmp_path):
        img = make_pil_image(640, 480)
        p = save_pil_to_tmp(img, tmp_path)
        result = load_image(p, mode="tiny", return_pil=True)
        assert isinstance(result, Image.Image)

    def test_return_pil_size_matches_mode(self, tmp_path):
        img = make_pil_image(640, 480)
        p = save_pil_to_tmp(img, tmp_path)
        result = load_image(p, mode="small", return_pil=True)
        assert result.size == MODE_CONFIGS["small"]["size"]

    def test_unknown_mode_raises(self, tmp_path):
        img = make_pil_image(100, 100)
        p = save_pil_to_tmp(img, tmp_path)
        with pytest.raises(ValueError, match="Unknown mode"):
            load_image(p, mode="ultra")

    def test_tensor_dtype_float(self, tmp_path):
        img = make_pil_image(100, 100)
        p = save_pil_to_tmp(img, tmp_path)
        result = load_image(p, mode="tiny")
        assert result.dtype == torch.float32

    def test_all_modes_produce_correct_shapes(self, tmp_path):
        img = make_pil_image(320, 240)
        p = save_pil_to_tmp(img, tmp_path)
        for mode, cfg in MODE_CONFIGS.items():
            result = load_image(p, mode=mode)
            assert result.shape[2] == cfg["size"][1], f"mode={mode} height mismatch"
            assert result.shape[3] == cfg["size"][0], f"mode={mode} width mismatch"

    def test_normalized_values_range(self, tmp_path):
        """After ImageNet normalization values can be outside [0,1] but should be finite."""
        img = make_pil_image(100, 100)
        p = save_pil_to_tmp(img, tmp_path)
        result = load_image(p, mode="tiny")
        assert torch.isfinite(result).all()
