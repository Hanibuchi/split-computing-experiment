"""設定の読み込み（base による継承・コマンドライン上書き）のテスト。"""

from pathlib import Path

import pytest
import yaml

from splitcomp.config import PacketLossConfig, load_config, upgrade_legacy_rdc_name, upgrade_legacy_rdc_row

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def _write(path: Path, data: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def test_base_merges_dicts_and_replaces_lists(tmp_path):
    _write(tmp_path / "configs" / "main.yaml", {
        "experiment_name": "main",
        "data": {"name": "ucf101", "kwargs": {"num_clips": None, "size": 224}},
        "bits": [2, 4, 8],
        "seeds": [0, 1, 2],
    })
    # base は子の YAML のフォルダからの相対パス
    child = _write(tmp_path / "configs" / "quick" / "child.yaml", {
        "base": "../main.yaml",
        "experiment_name": "quick",
        "data": {"kwargs": {"num_clips": 2}},
        "bits": [4],
    })
    cfg = load_config(PacketLossConfig, child, ["seeds=[0]"])
    assert cfg.experiment_name == "quick"
    assert cfg.data.name == "ucf101"  # dict は項目ごとにマージ
    assert cfg.data.kwargs == {"num_clips": 2, "size": 224}
    assert cfg.bits == [4]  # list は丸ごと置き換え
    assert cfg.seeds == [0]  # コマンドラインの上書きが最優先


def test_base_cycle(tmp_path):
    _write(tmp_path / "a.yaml", {"base": "b.yaml"})
    _write(tmp_path / "b.yaml", {"base": "a.yaml"})
    with pytest.raises(ValueError, match="循環"):
        load_config(PacketLossConfig, tmp_path / "a.yaml")


def test_packet_loss_quick_config():
    full = load_config(PacketLossConfig, CONFIGS / "packet_loss_ucf101.yaml")
    quick = load_config(PacketLossConfig, CONFIGS / "packet_loss_ucf101_quick.yaml")
    assert quick.experiment_name != full.experiment_name
    assert [t.model.name for t in quick.targets] == ["resnet50", "vgg16"]
    assert {l.name for l in quick.losses if l.p > 0} == {"gilbert"}
    assert any(l.p == 0 for l in quick.losses)  # agreement_drop の基準
    # 減らしていない条件は本番と同じ
    assert quick.schemes == full.schemes
    assert quick.bits == full.bits
    assert quick.seeds == full.seeds
    assert quick.data == full.data


def test_packet_loss_main_config():
    """メイン実験の設定が方針（論文と同じビット数・Bernoulli と単純 Gilbert だけ・p_step は D+DZ+QA 以外 intra）どおりか。"""
    cfg = load_config(PacketLossConfig, CONFIGS / "packet_loss_ucf101.yaml")
    assert cfg.bits == [2, 4, 6, 8]  # 論文 Table 8 と同じ
    assert cfg.gop == 30
    assert {l.name for l in cfg.losses} == {"bernoulli", "gilbert"}
    assert sum(l.p == 0 for l in cfg.losses) == 1  # agreement_drop の基準
    assert [s.name for s in cfg.schemes] == [
        "F+Sym", "D+Sym", "D+DZ", "D+DZ+QA", "D+DZ+S2", "D+DZ+S5", "D+DZ+RPS", "D+DZ+RPS3", "D+DZ+FEC10", "D+DZ+FEC25",
        "D+DZ+G10", "D+DZ+G5", "D+DZ+ARQ1", "D+DZ+ARQ", "H264",
    ]
    # q を I フレームにそろえる工夫の効果を見る D+DZ+QA だけが論文の設定（adaptive）
    assert {s.name for s in cfg.schemes if s.p_step != "intra"} == {"D+DZ+QA"}
    assert next(s for s in cfg.schemes if s.name == "D+DZ+QA").p_step == "adaptive"
    assert all(s.restorer is None for s in cfg.schemes)


def test_packet_loss_thesis_config():
    """卒論のメイン実験（packet_loss_ucf101_thesis.yaml）: 方式 11（提案手法 SDC / SDC3 を含む）、Bernoulli と単純 Gilbert（L = 2/3/4）、ほかは本番と同じ。"""
    full = load_config(PacketLossConfig, CONFIGS / "packet_loss_ucf101.yaml")
    cfg = load_config(PacketLossConfig, CONFIGS / "packet_loss_ucf101_thesis.yaml")
    assert [s.name for s in cfg.schemes] == [
        "F+Sym", "D+Sym", "D+DZ", "SDC", "SDC3", "D+DZ+RPS", "D+DZ+RPS3", "D+DZ+FEC10", "D+DZ+FEC25", "D+DZ+G10", "D+DZ+G5",
    ]
    # 本番と同じ名前の方式は、定義も本番と同じ（ARQ・H264 などは入れない）
    import dataclasses

    same = {s.name: s for s in full.schemes}
    assert all(dataclasses.asdict(s) == dataclasses.asdict(same[s.name]) for s in cfg.schemes if s.name not in ("SDC", "SDC3"))
    # SDC / SDC3 は本番に無いので、SDC の小実験（packet_loss_ucf101_sdc.yaml）の定義と同じことを確かめる
    sdc = {s.name: s for s in load_config(PacketLossConfig, CONFIGS / "packet_loss_ucf101_sdc.yaml").schemes}
    assert all(dataclasses.asdict(s) == dataclasses.asdict(sdc[s.name]) for s in cfg.schemes if s.name in ("SDC", "SDC3"))
    assert {s.name: (s.sync, s.feedback_delay) for s in cfg.schemes if s.sync} == {"SDC": (True, 1), "SDC3": (True, 3)}
    assert not any(s.arq or s.codec for s in cfg.schemes)
    assert sum(l.p == 0 for l in cfg.losses) == 1
    lossy = [(l.name, l.p, l.burst_len if l.name == "gilbert" else None) for l in cfg.losses if l.p > 0]
    ps = [0.01, 0.05, 0.1]
    assert sorted(lossy, key=str) == sorted([("bernoulli", p, None) for p in ps]
                                            + [("gilbert", p, L) for L in (2, 3, 4) for p in ps], key=str)
    assert cfg.losses == full.losses  # 損失の条件は本番と同じ
    assert len({l.display_name() for l in cfg.losses}) == len(cfg.losses)  # 結果の loss 列で区別できる
    assert cfg.targets == full.targets and len(cfg.targets) == 12
    assert (cfg.bits, cfg.gop, cfg.mtu, cfg.seeds, cfg.data) == (full.bits, full.gop, full.mtu, full.seeds, full.data)
    import importlib.util

    spec = importlib.util.spec_from_file_location("packet_loss_sweep", CONFIGS.parent / "scripts" / "packet_loss_sweep.py")
    sweep = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sweep)
    sweep.validate_schemes(cfg)


def test_legacy_config_is_read_as_rdc(tmp_path):
    """旧名（RDC / RDC3 / RDC+F5、さらに古い D+DZ+PRS / prs: true）や rps: true の設定も、今の D+DZ+RPS の名前で読める（以前の実行フォルダを --resume するため）。

    その頃の NACK の既定は any だったので、ポリシーの付かない名前は D+DZ+RPS+ANY に、RDC+F5 は今の D+DZ+RPS になる。
    """
    path = _write(tmp_path / "old.yaml", {"schemes": [
        {"name": "D+DZ", "scheme": "dpcm", "p_quant": "dz"},
        {"name": "D+DZ+PRS3", "scheme": "dpcm", "p_quant": "dz", "prs": True, "feedback_delay": 3},
        {"name": "D+DZ+QI+PRS", "scheme": "dpcm", "p_quant": "dz", "prs": True},
        {"name": "D+DZ+RPS", "scheme": "dpcm", "p_quant": "dz", "rps": True},
        {"name": "D+DZ+RPS+FEC", "scheme": "dpcm", "p_quant": "dz", "rps": True, "fec": 0.25},
        {"name": "RDC3", "scheme": "dpcm", "p_quant": "dz", "rdc": True, "feedback_delay": 3},
        {"name": "RDC+F5", "scheme": "dpcm", "p_quant": "dz", "rdc": True, "nack": "frame", "nack_threshold": 0.05},
    ]})
    cfg = load_config(PacketLossConfig, path)
    assert [s.name for s in cfg.schemes] == [
        "D+DZ", "D+DZ+RPS3+ANY", "D+DZ+RPS+ANY+QI", "D+DZ+RPS+ANY", "D+DZ+RPS+ANY+FEC", "D+DZ+RPS3+ANY", "D+DZ+RPS"]
    assert [s.rdc for s in cfg.schemes] == [False, True, True, True, True, True, True]
    assert cfg.schemes[1].feedback_delay == 3
    for keys in (("prs", "rdc"), ("rps", "rdc"), ("prs", "rps")):
        with pytest.raises(KeyError):
            load_config(PacketLossConfig, _write(tmp_path / "both.yaml", {"schemes": [{k: True for k in keys}]}))


def test_legacy_result_rows_are_renamed():
    """旧名の結果の行は、列 rps / prs → rdc・方式名（RDC 系・D+DZ+PRS・rps 列のある D+DZ+RPS）を今の名前に読み替える
    （列の順は保つ。ほかの名前は変えない）。その頃の NACK の既定は any なので、ポリシーの付かない名前は D+DZ+RPS+ANY になる。"""
    for col, name in (("prs", "D+DZ+PRS3"), ("rps", "D+DZ+RPS3")):
        row = {"model": "resnet50", "scheme": name, "bits": 4, col: True, "feedback_delay": 3}
        assert upgrade_legacy_rdc_row(row) == {"model": "resnet50", "scheme": "D+DZ+RPS3+ANY", "bits": 4, "rdc": True, "feedback_delay": 3}
        assert list(upgrade_legacy_rdc_row(row)) == ["model", "scheme", "bits", "rdc", "feedback_delay"]
    assert upgrade_legacy_rdc_row({"scheme": "D+DZ+PRS"}) == {"scheme": "D+DZ+RPS+ANY"}  # gop_curve の行（rps 列なし）
    assert upgrade_legacy_rdc_row({"scheme": "D+DZ+RPS"}) == {"scheme": "D+DZ+RPS"}  # rps 列が無ければ今の名前
    # RDC と呼んでいた頃の結果（rdc 列はそのまま）
    assert upgrade_legacy_rdc_row({"scheme": "RDC3", "rdc": True}) == {"scheme": "D+DZ+RPS3+ANY", "rdc": True}
    for old, new in (("RDC", "D+DZ+RPS+ANY"), ("RDC+F5", "D+DZ+RPS"), ("RDC+F5+NI", "D+DZ+RPS+NI"), ("RDC+NI", "D+DZ+RPS+ANY+NI"),
                     ("RDC+F10+NI", "D+DZ+RPS+F10+NI"), ("RDC+KI", "D+DZ+RPS+KI"), ("RDC+RDO-D", "D+DZ+RPS+RDO-D"),
                     ("RDC+FEC", "D+DZ+RPS+ANY+FEC")):
        assert upgrade_legacy_rdc_name(old) == new
        assert upgrade_legacy_rdc_name(new) == new  # 2 回かけても変わらない
    assert upgrade_legacy_rdc_name("D+DZ+QI+RPS", legacy_rps=True) == "D+DZ+RPS+ANY+QI"
    for name in ("D+DZ", "F+Sym", "D+DZ+FEC10", "D+DZ+QI", "D+DZ+RPS", "D+DZ+RPS3", "D+DZ+RPS+ANY", "D+DZ+RPS+NI",
                 "D+DZ+RPS+FEC", "D+DZ+RPS+F10", "SDC", "SDC3", "H264"):
        assert upgrade_legacy_rdc_name(name) == name


def test_shuffle_is_default():
    """パケットへの詰め方は、既定で要素を並べ替える（Itahara et al. 2021）。"""
    assert PacketLossConfig().shuffle is True
    assert load_config(PacketLossConfig, CONFIGS / "packet_loss_ucf101.yaml").shuffle is True
    assert load_config(PacketLossConfig, CONFIGS / "packet_loss_ucf101.yaml", ["shuffle=false"]).shuffle is False


def test_rps_is_f5_in_every_config():
    """どの設定でも、D+DZ+RPS / D+DZ+RPS3 は既定の F5（frame、しきい値 5%、rdc_fallback: intra）。

    1 パケットでも落ちたら NACK する元の形は D+DZ+RPS+ANY（nack: any）。設定によって同じ名前が別の方式を指さないようにする。
    """
    from splitcomp.temporal.nack import DEFAULT_THRESHOLDS

    seen = 0
    for path in sorted(CONFIGS.glob("packet_loss_ucf101*.yaml")):
        cfg = load_config(PacketLossConfig, path)
        for s in cfg.schemes:
            if s.name in ("D+DZ+RPS", "D+DZ+RPS3"):
                seen += 1
                threshold = s.nack_threshold if s.nack_threshold is not None else DEFAULT_THRESHOLDS[s.nack]
                assert (s.rdc, s.nack, threshold, s.rdc_fallback) == (True, "frame", 0.05, "intra"), (path.name, s.name)
                assert s.feedback_delay == (3 if s.name == "D+DZ+RPS3" else 1), (path.name, s.name)
            if s.name.startswith("D+DZ+RPS+ANY"):
                assert s.nack == "any", (path.name, s.name)
    assert seen >= 8  # 本番・卒論（2 つずつ）と NACK・SDC の小実験
