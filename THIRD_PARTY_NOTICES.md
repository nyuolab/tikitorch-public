# Third-party components

TikiTorch is distributed under GPL-3.0-or-later as stated in [LICENSE](LICENSE).
Its runtime dependencies (`torch`, `numpy`, optional `triton`/`scipy`) retain their
own licenses.

## PyTorch

TikiTorch depends on PyTorch but does not redistribute PyTorch in its source tree.
PyTorch is an independently governed project with its own license and trademarks.
TikiTorch is not affiliated with or sponsored by the PyTorch Foundation. See the
[PyTorch brand guidelines](https://pytorch.org/brand-guidelines/) before using its
name or brand materials in release promotion.

## Excluded AWS FPGA HDK RTL

Earlier internal research prototypes contained four SystemVerilog wrappers under
`tikitorch/hardware/hdk/` whose DDR-controller wiring was adapted from the AWS FPGA HDK
`unused_ddr_template`, along with historical inspection logs referencing vendor snapshots.
All AWS HDK RTL (`tikitorch/hardware/hdk/`) and `ddr_arch` vendor metadata have been
**excluded from this release tree** and recorded as `"excluded_from_release"` in
[docs/release_provenance.json](docs/release_provenance.json).

The public GitHub distribution is published from a clean orphan release branch whose
Git history contains zero vendor RTL, design checkpoints, or `Developer_CL` archives.
Verify provenance status at any time with:

```bash
python scripts/check_release_provenance.py --inventory-only
python scripts/check_release_provenance.py
```

## Research references

Bibliographic entries and links identify related work; they do not incorporate the
referenced implementations into TikiTorch. If a future contribution vendors third-party
code or data, it must include provenance, its complete applicable license, and a
compatibility review before release.
