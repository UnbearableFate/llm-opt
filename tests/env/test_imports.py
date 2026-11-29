"""Import paths the framework depends on (H00 plan section 2.2); must exist in EO v0.5.0."""


def test_torch_adamw():
    from torch.optim import AdamW

    assert AdamW is not None


def test_eo_muon():
    from emerging_optimizers.orthogonalized_optimizers import Muon

    assert Muon is not None


def test_eo_legacy_soap():
    from emerging_optimizers.legacy_soap import SOAP

    assert SOAP is not None


def test_eo_shampoo_family():
    from emerging_optimizers.shampoo import KlShampoo, KlSoapV3, Shampoo

    assert all(c is not None for c in (Shampoo, KlShampoo, KlSoapV3))
