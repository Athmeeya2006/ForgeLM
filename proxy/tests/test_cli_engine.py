"""forge-firewall must start the engine with the PII encoder (the shipped
detector), not only the previous generative decoder."""

from proxy.cli import engine_command


def test_encoder_and_decoder(tmp_path):
    enc, dec = tmp_path / "encoder.bin", tmp_path / "model.bin"
    enc.write_bytes(b"x")
    dec.write_bytes(b"x")
    cmd = engine_command("srv", str(enc), str(dec), "tok.bin", 8081)
    assert cmd[cmd.index("--encoder") + 1] == str(enc)
    assert cmd[cmd.index("--weights") + 1] == str(dec)


def test_encoder_only(tmp_path):
    enc = tmp_path / "encoder.bin"
    enc.write_bytes(b"x")
    cmd = engine_command("srv", str(enc), str(tmp_path / "missing.bin"), "tok.bin", 8081)
    assert cmd[cmd.index("--weights") + 1] == "none"
    assert "--encoder" in cmd


def test_decoder_only(tmp_path):
    dec = tmp_path / "model.bin"
    dec.write_bytes(b"x")
    cmd = engine_command("srv", str(tmp_path / "missing.bin"), str(dec), "tok.bin", 8081)
    assert "--encoder" not in cmd
    assert cmd[cmd.index("--weights") + 1] == str(dec)
