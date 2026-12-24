"""PD-conditioned ConStruct with edge-switching noise (see METHOD.md).

Imports ConStruct, the GFlowNet package (topo_gfn) and, for the TAM backbone / PDM loss only, TAGG
as libraries; nothing in any of them is modified.

repro snapshot: every path is relative to the package root (repro/), so the package works wherever
repro/ is copied. Layout expected there:
    repro/pd_diffusion/pd_construct/     this package
    repro/pd_diffusion/ConStruct-main/   the parts of ConStruct this package imports
    repro/gflownet/topo_gfn/             the GFlowNet package (PD schedule, env, persistence)
    repro/baselines/tagg/                TAGG (needs src/models, src/metrics); override with PDC_TAGG_ROOT
"""
import os
import pathlib
import sys

CODE_ROOT = pathlib.Path(__file__).resolve().parents[1]              # repro/pd_diffusion/
REPRO_ROOT = CODE_ROOT.parent                                        # repro/
PD_GRAPH_GEN = REPRO_ROOT / "gflownet"                               # where topo_gfn lives (name kept)
CONSTRUCT_ROOT = CODE_ROOT / "ConStruct-main"


def _tagg_root() -> pathlib.Path:
    env = os.environ.get("PDC_TAGG_ROOT")
    if env:
        return pathlib.Path(env).resolve()
    for name in ("tagg", "TAGG-main"):
        p = REPRO_ROOT / "baselines" / name
        if (p / "src").is_dir():
            return p
    return REPRO_ROOT / "baselines" / "tagg"


TAGG_ROOT = _tagg_root()                                             # TAM backbone and PDM loss

# pd_construct.* resolves from CODE_ROOT and topo_gfn.* from PD_GRAPH_GEN (both already on PYTHONPATH
# via run_py, added here for direct use); ConStruct.*; ConStruct's own bare imports (utils, ...); TAGG's src.*
for p in (CODE_ROOT, PD_GRAPH_GEN, CONSTRUCT_ROOT, CONSTRUCT_ROOT / "ConStruct", TAGG_ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
