"""TAGG / DiGress is_sbm_graph (strict) for a batch of graphs. Needs graph_tool (the tagg env).

    python -m eval.sbm_validity graphs.npz out.json      # npz of uint8 adjacencies -> JSON list of bools

Only numpy / scipy / networkx / graph_tool are imported, so it runs in the tagg env as well.
"""
import json
import sys

import networkx as nx
import numpy as np


def is_sbm(G, p_intra=0.3, p_inter=0.005, refinement_steps=1000):
    import graph_tool.all as gt
    from scipy.stats import chi2
    adj = nx.adjacency_matrix(G).toarray()
    g = gt.Graph()
    g.add_edge_list(np.transpose(adj.nonzero()))
    try:
        state = gt.minimize_blockmodel_dl(g)
    except ValueError:
        return False
    for _ in range(refinement_steps):
        state.multiflip_mcmc_sweep(beta=np.inf, niter=10)
    b = gt.contiguous_map(state.get_blocks())
    state = state.copy(b=b)
    e = state.get_matrix()
    nb = state.get_nonempty_B()
    nc = state.get_nr().get_array()[:nb]
    ec = e.todense()[:nb, :nb]
    if (nc > 40).sum() > 0 or (nc < 20).sum() > 0 or nb > 5 or nb < 2:
        return False
    pin = np.diagonal(ec) / (nc * (nc - 1) + 1e-6)
    mx = nc.reshape((-1, 1)) @ nc.reshape((1, -1))
    np.fill_diagonal(ec, 0)
    pout = ec / (mx + 1e-6)
    Wi = (pin - p_intra) ** 2 / (pin * (1 - pin) + 1e-6)
    Wo = (pout - p_inter) ** 2 / (pout * (1 - pout) + 1e-6)
    W = Wo.copy()
    np.fill_diagonal(W, Wi)
    return float((1 - chi2.cdf(abs(W), 1)).mean()) > 0.9


def main(fin, fout):
    z = np.load(fin)
    keys = sorted(z.files, key=lambda k: int(k.split("_")[-1]))      # arr_0, arr_1, ...
    res = [bool(is_sbm(nx.from_numpy_array(z[k]))) for k in keys]
    json.dump(res, open(fout, "w"))
    print(f"[sbm_validity] {sum(res)}/{len(res)} valid SBM graphs", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
