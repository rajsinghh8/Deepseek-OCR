"""Tests for utils/image_io.py"""
import pytest
import numpy as np
import torch
from PIL import Image
from unittest.mock import patch, MagicMock
import io
import os
import tempfile

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_rgb_image(w=200, h=150, color=(128, 64, 32)) -> Image.Image:
    """Return a small solid-colour PIL RGB image."""
    return Image.new("RGB", (w, h), color)


def save_temp_image(img: Image.Image, suffix=".jpg") -> str:
    """Save img to a temp file and return the path."""
    fd, path = tempfile.mkstemp(suffix=suffix)
    os.close(fd)
    img.save(path)
    return path


# ---------------------------------------------------------------------------
# MODE_CONFIGS
# ---------------------------------------------------------------------------

class TestModeConfigs:
    def test_all_expected_modes_present(self):
        from utils.image_io import MODE_CONFIGS
        for mode in ("tiny", "small", "base", "large"):
            assert mode in MODE_CONFIGS

    def test_mode_config_keys(self):
        from utils.image_io import MODE_CONFIGS
        for mode, cfg in MODE_CONFIGS.items():
            assert "size" in cfg
            assert "tokens" in cfg
            assert "pad" in cfg

    def test_tiny_no_pad(self):
        from utils.image_io import MODE_CONFIGS
        assert MODE_CONFIGS["tiny"]["pad"] is False

    def test_small_no_pad(self):
        from utils.image_io import MODE_CONFIGS
        assert MODE_CONFIGS["small"]["pad"] is False

    def test_base_pad(self):
        from utils.image_io import MODE_CONFIGS
        assert MODE_CONFIGS["base"]["pad"] is True

    def test_large_pad(self):
        from utils.image_io import MODE_CONFIGS
        assert MODE_CONFIGS["large"]["pad"] is True

    def test_token_counts_positive(self):
        from utils.image_io import MODE_CONFIGS
        for mode, cfg in MODE_CONFIGS.items():
            assert cfg["tokens"] > 0

    def test_sizes_are_tuples_of_two(self):
        from utils.image_io import MODE_CONFIGS
        for mode, cfg in MODE_CONFIGS.items():
            assert isinstance(cfg["size"], tuple)
            assert len(cfg["size"]) == 2


# ---------------------------------------------------------------------------
# load_image – tensor output
# ---------------------------------------------------------------------------

class TestLoadImage:
    @pytest.fixture(autouse=True)
    def tmp_image(self, tmp_path):
        img = make_rgb_image(300, 200)
        self.img_path = str(tmp_path / "test.jpg")
        img.save(self.img_path)

    def test_returns_tensor(self):
        from utils.image_io import load_image
        result = load_image(self.img_path, mode="tiny")
        assert isinstance(result, torch.Tensor)

    def test_tensor_shape_tiny(self):
        from utils.image_io import load_image, MODE_CONFIGS
        result = load_image(self.img_path, mode="tiny")
        h, w = MODE_CONFIGS["tiny"]["size"]
        assert result.shape == (1, 3, h, w)

    def test_tensor_shape_small(self):
        from utils.image_io import load_image, MODE_CONFIGS
        result = load_image(self.img_path, mode="small")
        h, w = MODE_CONFIGS["small"]["size"]
        assert result.shape == (1, 3, h, w)

    def test_tensor_shape_base(self):
        from utils.image_io import load_image, MODE_CONFIGS
        result = load_image(self.img_path, mode="base")
        h, w = MODE_CONFIGS["base"]["size"]
        assert result.shape == (1, 3, h, w)

    def test_tensor_shape_large(self):
        from utils.image_io import load_image, MODE_CONFIGS
        result = load_image(self.img_path, mode="large")
        h, w = MODE_CONFIGS["large"]["size"]
        assert result.shape == (1, 3, h, w)

    def test_tensor_dtype_float32(self):
        from utils.image_io import load_image
        result = load_image(self.img_path, mode="tiny")
        assert result.dtype == torch.float32

    def test_invalid_mode_raises(self):
        from utils.image_io import load_image
        with pytest.raises((ValueError, KeyError)):
            load_image(self.img_path, mode="nonexistent")

    def test_return_pil_flag(self):
        from utils.image_io import load_image
        result = load_image(self.img_path, mode="tiny", return_pil=True)
        assert isinstance(result, Image.Image)

    def test_return_pil_size_tiny(self):
        from utils.image_io import load_image, MODE_CONFIGS
        result = load_image(self.img_path, mode="tiny", return_pil=True)
        expected = MODE_CONFIGS["tiny"]["size"]
        assert result.size == expected

    def test_normalized_values_reasonable(self):
        """After ImageNet normalization values should roughly span [-3, 3]."""
        from utils.image_io import load_image
        result = load_image(self.img_path, mode="tiny")
        assert result.min().item() < 2.0   # not all very high
        assert result.max().item() > -2.0  # not all very low


# ---------------------------------------------------------------------------
# resize_and_pad
# ---------------------------------------------------------------------------

class TestResizeAndPad:
    def test_output_size(self):
        from utils.image_io import resize_and_pad
        img = make_rgb_image(300, 200)
        out = resize_and_pad(img, (512, 512))
        assert out.size == (512, 512)

    def test_output_is_rgb(self):
        from utils.image_io import resize_and_pad
        img = make_rgb_image(100, 100)
        out = resize_and_pad(img, (256, 256))
        assert out.mode == "RGB"

    def test_wide_image_padded_vertically(self):
        from utils.image_io import resize_and_pad
        img = make_rgb_image(400, 100)  # very wide
        out = resize_and_pad(img, (256, 256))
        assert out.size == (256, 256)
        # Padding colour (white) should appear somewhere in the image
        arr = np.array(out)
        # corners should be white-ish
        assert arr[0, 0].tolist() == [255, 255, 255]

    def test_tall_image_padded_horizontally(self):
        from utils.image_io import resize_and_pad
        img = make_rgb_image(100, 400)
        out = resize_and_pad(img, (256, 256))
        assert out.size == (256, 256)

    def test_custom_pad_color(self):
        from utils.image_io import resize_and_pad
        img = make_rgb_image(100, 200, color=(0, 0, 0))
        out = resize_and_pad(img, (256, 256), pad_color=(0, 0, 255))
        arr = np.array(out)
        # Top-left corner should be padding colour
        assert arr[0, 0, 2] == 255  # Blue channel

    def test_square_image_no_extra_pad(self):
        from utils.image_io import resize_and_pad
        img = make_rgb_image(100, 100)
        out = resize_and_pad(img, (100, 100))
        assert out.size == (100, 100)


# ---------------------------------------------------------------------------
# calculate_valid_tokens
# ---------------------------------------------------------------------------

class TestCalculateValidTokens:
    def test_full_image_no_pad(self):
        from utils.image_io import calculate_valid_tokens
        result = calculate_valid_tokens(256, 256, 256, 256, 100)
        assert result == 100

    def test_half_area(self):
        from utils.image_io import calculate_valid_tokens
        # orig 128x256 → scale=1, fits exactly in 256x256
        # scaled 128x256 → ratio = (128/256)*(256/256) = 0.5
        result = calculate_valid_tokens(128, 256, 256, 256, 100)
        assert result == 50

    def test_result_is_int(self):
        from utils.image_io import calculate_valid_tokens
        result = calculate_valid_tokens(300, 200, 512, 512, 256)
        assert isinstance(result, int)

    def test_result_nonnegative(self):
        from utils.image_io import calculate_valid_tokens
        result = calculate_valid_tokens(10, 10, 512, 512, 256)
        assert result >= 0

    def test_result_leq_total_tokens(self):
        from utils.image_io import calculate_valid_tokens
        result = calculate_valid_tokens(300, 400, 512, 512, 256)
        assert result <= 256
