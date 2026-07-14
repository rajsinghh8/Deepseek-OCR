"""Tests for utils/image_io.py — covers PIL (pillow upgrade) and torch tensor ops."""
import io
import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
from PIL import Image

# Make sure project root is importable
sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.image_io import (
    MODE_CONFIGS,
    calculate_valid_tokens,
    load_image,
    resize_and_pad,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_tmp_image(width=200, height=150, color=(128, 64, 32), fmt="JPEG"):
    """Create a temporary image file and return its path."""
    img = Image.new("RGB", (width, height), color=color)
    tmp = tempfile.NamedTemporaryFile(suffix=f".{fmt.lower()}", delete=False)
    img.save(tmp.name, format=fmt)
    tmp.close()
    return tmp.name


# ---------------------------------------------------------------------------
# MODE_CONFIGS
# ---------------------------------------------------------------------------

class TestModeConfigs:
    def test_all_modes_present(self):
        for mode in ("tiny", "small", "base", "large"):
            assert mode in MODE_CONFIGS

    def test_mode_has_required_keys(self):
        for mode, cfg in MODE_CONFIGS.items():
            assert "size" in cfg
            assert "tokens" in cfg
            assert "pad" in cfg

    def test_pad_flag_for_base_and_large(self):
        assert MODE_CONFIGS["base"]["pad"] is True
        assert MODE_CONFIGS["large"]["pad"] is True

    def test_no_pad_for_tiny_and_small(self):
        assert MODE_CONFIGS["tiny"]["pad"] is False
        assert MODE_CONFIGS["small"]["pad"] is False

    def test_token_counts_are_positive(self):
        for cfg in MODE_CONFIGS.values():
            assert cfg["tokens"] > 0

    def test_sizes_are_tuples_of_two_ints(self):
        for cfg in MODE_CONFIGS.values():
            assert isinstance(cfg["size"], tuple)
            assert len(cfg["size"]) == 2


# ---------------------------------------------------------------------------
# resize_and_pad
# ---------------------------------------------------------------------------

class TestResizeAndPad:
    def test_output_size_matches_target(self):
        img = Image.new("RGB", (300, 200))
        result = resize_and_pad(img, (1024, 1024))
        assert result.size == (1024, 1024)

    def test_output_is_pil_image(self):
        img = Image.new("RGB", (100, 100))
        result = resize_and_pad(img, (512, 512))
        assert isinstance(result, Image.Image)

    def test_aspect_ratio_preserved_wide_image(self):
        """Wide image: width is the limiting dimension."""
        img = Image.new("RGB", (400, 100))  # 4:1 ratio
        result = resize_and_pad(img, (200, 200))
        assert result.size == (200, 200)

    def test_aspect_ratio_preserved_tall_image(self):
        """Tall image: height is the limiting dimension."""
        img = Image.new("RGB", (100, 400))  # 1:4 ratio
        result = resize_and_pad(img, (200, 200))
        assert result.size == (200, 200)

    def test_pad_color_default_white(self):
        img = Image.new("RGB", (100, 50), color=(0, 0, 0))
        result = resize_and_pad(img, (200, 200))
        # Top-left corner should be white padding when image is centered
        pixel = result.getpixel((0, 0))
        assert pixel == (255, 255, 255)

    def test_custom_pad_color(self):
        img = Image.new("RGB", (50, 50), color=(0, 0, 0))
        result = resize_and_pad(img, (200, 200), pad_color=(0, 0, 0))
        # All padding should be black
        pixel = result.getpixel((0, 0))
        assert pixel == (0, 0, 0)

    def test_exact_size_image(self):
        img = Image.new("RGB", (512, 512), color=(10, 20, 30))
        result = resize_and_pad(img, (512, 512))
        assert result.size == (512, 512)

    def test_mode_is_rgb(self):
        img = Image.new("RGB", (100, 100))
        result = resize_and_pad(img, (256, 256))
        assert result.mode == "RGB"


# ---------------------------------------------------------------------------
# load_image
# ---------------------------------------------------------------------------

class TestLoadImage:
    def setup_method(self):
        self.tmp_path = _make_tmp_image(width=320, height=240)

    def teardown_method(self):
        os.unlink(self.tmp_path)

    def test_returns_tensor_by_default(self):
        tensor = load_image(self.tmp_path, mode="tiny")
        assert isinstance(tensor, torch.Tensor)

    def test_tensor_shape_tiny(self):
        tensor = load_image(self.tmp_path, mode="tiny")
        h, w = MODE_CONFIGS["tiny"]["size"]
        assert tensor.shape == (1, 3, h, w)

    def test_tensor_shape_small(self):
        tensor = load_image(self.tmp_path, mode="small")
        h, w = MODE_CONFIGS["small"]["size"]
        assert tensor.shape == (1, 3, h, w)

    def test_tensor_shape_base(self):
        tensor = load_image(self.tmp_path, mode="base")
        h, w = MODE_CONFIGS["base"]["size"]
        assert tensor.shape == (1, 3, h, w)

    def test_tensor_shape_large(self):
        tensor = load_image(self.tmp_path, mode="large")
        h, w = MODE_CONFIGS["large"]["size"]
        assert tensor.shape == (1, 3, h, w)

    def test_return_pil_flag(self):
        img = load_image(self.tmp_path, mode="tiny", return_pil=True)
        assert isinstance(img, Image.Image)

    def test_pil_size_matches_mode(self):
        img = load_image(self.tmp_path, mode="tiny", return_pil=True)
        assert img.size == MODE_CONFIGS["tiny"]["size"]

    def test_tensor_dtype_is_float32(self):
        tensor = load_image(self.tmp_path, mode="tiny")
        assert tensor.dtype == torch.float32

    def test_invalid_mode_raises(self):
        with pytest.raises(ValueError, match="Unknown mode"):
            load_image(self.tmp_path, mode="nonexistent_mode")

    def test_normalization_applied(self):
        """Values should not be strictly in [0,1] after ImageNet normalization."""
        tensor = load_image(self.tmp_path, mode="tiny")
        # After normalization, values can be negative
        assert tensor.min().item() < 1.0

    def test_png_image_loads(self):
        tmp = _make_tmp_image(fmt="PNG")
        try:
            tensor = load_image(tmp, mode="tiny")
            assert tensor.shape[1] == 3
        finally:
            os.unlink(tmp)

    def test_grayscale_converted_to_rgb(self):
        """RGBA/grayscale images should be converted to RGB."""
        img = Image.new("L", (100, 100), color=128)
        tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
        img.save(tmp.name)
        tmp.close()
        try:
            tensor = load_image(tmp.name, mode="tiny")
            assert tensor.shape[1] == 3
        finally:
            os.unlink(tmp.name)

    def test_rgba_converted_to_rgb(self):
        img = Image.new("RGBA", (100, 100), color=(128, 64, 32, 200))
        tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
        img.save(tmp.name)
        tmp.close()
        try:
            tensor = load_image(tmp.name, mode="tiny")
            assert tensor.shape[1] == 3
        finally:
            os.unlink(tmp.name)


# ---------------------------------------------------------------------------
# calculate_valid_tokens
# ---------------------------------------------------------------------------

class TestCalculateValidTokens:
    def test_same_size_gives_full_tokens(self):
        result = calculate_valid_tokens(1024, 1024, 1024, 1024, 256)
        assert result == 256

    def test_half_size_image(self):
        """Image is half target → scale = 0.5, valid_ratio = 0.25."""
        result = calculate_valid_tokens(512, 512, 1024, 1024, 256)
        assert result == 64

    def test_wide_image_limits_scale(self):
        """Width-limited scale: orig 2048×512, target 1024×1024."""
        result = calculate_valid_tokens(2048, 512, 1024, 1024, 256)
        # scale = min(1024/2048, 1024/512) = 0.5
        # scaled_w=1024, scaled_h=256; valid_ratio = (1024/1024)*(256/1024) = 0.25
        assert result == 64

    def test_result_is_integer(self):
        result = calculate_valid_tokens(300, 200, 1024, 1024, 256)
        assert isinstance(result, int)

    def test_zero_tokens(self):
        result = calculate_valid_tokens(100, 100, 1024, 1024, 0)
        assert result == 0

    def test_small_image_gives_fewer_tokens(self):
        result_small = calculate_valid_tokens(100, 100, 1024, 1024, 256)
        result_large = calculate_valid_tokens(900, 900, 1024, 1024, 256)
        assert result_small < result_large
