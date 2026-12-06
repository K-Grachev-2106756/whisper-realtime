import pytest

torch = pytest.importorskip("torch")

from whisper_realtime.static_quant import (
    install_quantized_linears,
    linear_module_names,
    load_quantized_weights,
    observe_linears,
    quantize_observed,
    save_quantized_weights,
)

WIDTH = 32


class Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(WIDTH, WIDTH)

    def forward(self, values):
        return self.proj(values)


class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = Block()
        self.decoder = Block()

    def forward(self, values):
        return self.decoder(self.encoder(values))


def _calibrated_specs(model, scheme, values):
    names = linear_module_names(model, scheme)
    with observe_linears(model, names) as ranges:
        model(values)
    return quantize_observed(model, ranges, scheme)


def test_calibration_channel_changes_the_saved_scales():
    torch.manual_seed(0)
    first = Net().eval()
    second = Net().eval()
    second.load_state_dict(first.state_dict())
    left = torch.zeros(8, WIDTH)
    left[:, 0] = 5
    right = torch.zeros(8, WIDTH)
    right[:, 1] = 5
    left_specs = _calibrated_specs(first, "static-int8", left)
    right_specs = _calibrated_specs(second, "static-int8", right)
    assert left_specs["encoder.proj"]["act_scale"][0] > left_specs["encoder.proj"]["act_scale"][1]
    assert not torch.equal(left_specs["encoder.proj"]["act_scale"], right_specs["encoder.proj"]["act_scale"])


def test_scheme_selects_one_stack_and_the_file_roundtrips(tmp_path):
    torch.manual_seed(1)
    model = Net().eval()
    values = torch.randn(2, WIDTH)
    specs = _calibrated_specs(model, "encoder-static-int8", values)
    assert list(specs) == ["encoder.proj"]
    path = tmp_path / "weights.pt"
    save_quantized_weights(path, "encoder-static-int8", specs)
    scheme, loaded = load_quantized_weights(path)
    assert scheme == "encoder-static-int8"
    assert torch.equal(loaded["encoder.proj"]["act_scale"], specs["encoder.proj"]["act_scale"])
    assert loaded["encoder.proj"]["weight"].dtype == torch.int8
    assert loaded["encoder.proj"]["bits"] == 8

    fresh = Net().eval()
    assert install_quantized_linears(fresh, "encoder-static-int8", loaded) == 1
    assert type(fresh.encoder.proj) is not torch.nn.Linear
    assert type(fresh.decoder.proj) is torch.nn.Linear
    with torch.no_grad():
        output = fresh(values)
    assert output.shape == (2, WIDTH)
    assert torch.isfinite(output).all()


def test_int4_forward_matches_the_dequantized_weights():
    torch.manual_seed(3)
    model = Net().eval()
    values = torch.randn(3, WIDTH)
    specs = _calibrated_specs(model, "static-int4", values)
    assert specs["encoder.proj"]["bits"] == 4
    assert specs["encoder.proj"]["group_size"] == 32
    fresh = Net().eval()
    install_quantized_linears(fresh, "static-int4", specs)
    spec = specs["encoder.proj"]
    integers = spec["weight"].float()
    grouped = integers.view(WIDTH, spec["scale"].shape[1], 32) * spec["scale"].unsqueeze(-1)
    weight = grouped.reshape(WIDTH, WIDTH)
    smoothed = values / spec["act_scale"]
    reference = torch.nn.functional.linear(smoothed, weight, spec["bias"])
    with torch.no_grad():
        # One linear, so compare the encoder output before the decoder.
        produced = fresh.encoder.proj(values)
    assert torch.allclose(produced, reference, atol=1e-4, rtol=1e-4)


def test_install_rejects_a_file_from_another_scheme():
    torch.manual_seed(2)
    model = Net().eval()
    specs = _calibrated_specs(model, "static-int8", torch.randn(2, WIDTH))
    fresh = Net().eval()
    with pytest.raises(RuntimeError, match="encoder-static-int8"):
        install_quantized_linears(fresh, "encoder-static-int8", specs)


def test_unseen_layer_is_not_quantized():
    model = Net().eval()
    names = linear_module_names(model, "static-int8")
    with observe_linears(model, names) as ranges:
        pass
    with pytest.raises(RuntimeError, match="did not reach"):
        quantize_observed(model, ranges, "static-int8")
