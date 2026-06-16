"""pgmpy factor operations and belief propagation demo (course Lab 2-3 link).

Why this module exists:
    The project proposal requires the classical MRF to be "implemented using
    pgmpy with factor operations and belief propagation from Lab 3." Full
    256x256x21 inference is intractable for generic pgmpy message passing, so
    this module demonstrates the *exact same* MRF semantics on a small,
    inspectable image patch:

        1. Build pgmpy ``DiscreteFactor`` unary and pairwise factors from the
           fitted MRF (same Gaussian unary energies and Potts pairwise energy
           used in the full model).
        2. Demonstrate explicit factor operations (product, marginalization,
           normalization) -- the Lab-3 factor algebra.
        3. Run pgmpy belief propagation (``BeliefPropagation.map_query``) to get
           the MAP labeling on the patch.
        4. Cross-check the pgmpy MAP against this project's own grid loopy BP
           implementation, showing the two inference engines agree.

Mathematical intuition:
    On a patch the joint is P(y) = (1/Z) prod_i psi_i(y_i) prod_{(i,j)} psi_ij,
    with psi_i = exp(-phi_i) and psi_ij = exp(-lambda[y_i != y_j]). Factor
    product and marginalization implement sum-product; MAP via belief
    propagation implements max-product / min-sum.

Computational complexity:
    Exact junction-tree BP on a kxk 4-connected grid has cost exponential in
    the grid treewidth, so the patch is kept small (default 3x3).
"""

from __future__ import annotations

import argparse
import logging

import numpy as np

from project.classical_mrf.belief_propagation import LoopyBeliefPropagation
from project.classical_mrf.inference import _read_rgb, _resize_image, fit_mrf
from project.config import CONFIG, VOC_CLASSES
from project.data.dataset import image_mask_paths
from project.utils import ensure_dir, save_json, setup_logging


def _node(r: int, c: int) -> str:
    return f"Y_{r}_{c}"


def _patch_unary_energies(patch_size: int, inference_size: int) -> np.ndarray:
    """Return a (patch_size, patch_size, num_classes) unary energy block.

    The energies come from the fitted MRF evaluated on the first test image,
    so the pgmpy demo uses genuine handcrafted-feature unary potentials.
    """

    segmenter = fit_mrf()
    image_path = image_mask_paths("test")[0][0]
    small_image = _resize_image(_read_rgb(image_path), inference_size)
    unary = segmenter.unary_energies(small_image)  # (H, W, C)
    # Take a central patch so it contains real spatial structure.
    start = inference_size // 2 - patch_size // 2
    block = unary[start : start + patch_size, start : start + patch_size, :]
    return block.astype(np.float64), segmenter.smoothness_lambda


def demonstrate_factor_operations(
    unary_block: np.ndarray, smoothness_lambda: float
) -> dict:
    """Build pgmpy factors and exercise product / marginalize / normalize."""

    from pgmpy.factors.discrete import DiscreteFactor

    num_classes = unary_block.shape[-1]
    # Two neighbouring pixels (0,0) and (0,1) and the edge between them.
    a, b = _node(0, 0), _node(0, 1)
    psi_a = np.exp(-unary_block[0, 0])
    psi_b = np.exp(-unary_block[0, 1])

    pairwise = np.full((num_classes, num_classes), smoothness_lambda)
    np.fill_diagonal(pairwise, 0.0)
    psi_ab = np.exp(-pairwise)

    fa = DiscreteFactor([a], [num_classes], psi_a)
    fb = DiscreteFactor([b], [num_classes], psi_b)
    fab = DiscreteFactor([a, b], [num_classes, num_classes], psi_ab.ravel())

    # Factor product:  psi_a * psi_b * psi_ab   (the patch-pair joint, unnormalized)
    joint = fa.product(fb, inplace=False).product(fab, inplace=False)

    # Marginalization:  sum out b  ->  belief over a
    marg_a = joint.marginalize([b], inplace=False)

    # Normalization:  belief -> probability distribution
    belief_a = marg_a.normalize(inplace=False)

    map_a = int(np.argmax(belief_a.values))
    logging.info("Factor operations on edge (%s, %s):", a, b)
    logging.info("  joint factor scope=%s cardinality=%s", joint.variables, joint.cardinality.tolist())
    logging.info("  P(%s) after marginalizing %s and normalizing -> argmax = %s (%s)",
                 a, b, map_a, VOC_CLASSES[map_a])

    return {
        "edge": [a, b],
        "joint_scope": list(joint.variables),
        "joint_cardinality": joint.cardinality.tolist(),
        "belief_a_distribution": belief_a.values.tolist(),
        "belief_a_argmax_class_id": map_a,
        "belief_a_argmax_class_name": VOC_CLASSES[map_a],
    }


def pgmpy_belief_propagation_map(
    unary_block: np.ndarray, smoothness_lambda: float, top_k: int = 5
) -> dict:
    """Run pgmpy belief propagation MAP inference over the whole patch.

    Exact junction-tree belief propagation is exponential in the grid
    treewidth, so with all 21 VOC labels a single clique would need 21^k
    entries. We therefore restrict inference to the ``top_k`` most likely
    classes on this patch (lowest total unary energy). The reduced-label MAP
    is then mapped back to the original VOC class ids for reporting.
    """

    from pgmpy.factors.discrete import DiscreteFactor
    from pgmpy.inference import BeliefPropagation

    try:  # pgmpy >= 1.1 renamed the discrete Markov network class
        from pgmpy.models import DiscreteMarkovNetwork as _Markov
    except ImportError:
        try:  # pgmpy 1.0.x
            from pgmpy.models import MarkovNetwork as _Markov  # type: ignore
        except ImportError:  # older pgmpy
            from pgmpy.models import MarkovModel as _Markov  # type: ignore

    h, w, full_classes = unary_block.shape
    # Keep only the most probable classes so exact BP stays tractable.
    total_energy = unary_block.reshape(-1, full_classes).sum(axis=0)
    keep = np.argsort(total_energy)[: min(top_k, full_classes)]
    keep = np.sort(keep)
    unary_block = unary_block[:, :, keep]
    num_classes = unary_block.shape[-1]
    logging.info("pgmpy BP restricted to top-%d classes: %s",
                 num_classes, [VOC_CLASSES[c] for c in keep])
    model = _Markov()
    nodes = [_node(r, c) for r in range(h) for c in range(w)]
    model.add_nodes_from(nodes)

    pairwise = np.full((num_classes, num_classes), smoothness_lambda)
    np.fill_diagonal(pairwise, 0.0)
    psi_pair = np.exp(-pairwise).ravel()

    factors = []
    # Unary factors.
    for r in range(h):
        for c in range(w):
            factors.append(DiscreteFactor([_node(r, c)], [num_classes], np.exp(-unary_block[r, c])))
    # Pairwise factors on 4-connected edges.
    edges = []
    for r in range(h):
        for c in range(w):
            for dr, dc in ((0, 1), (1, 0)):
                nr, nc = r + dr, c + dc
                if nr < h and nc < w:
                    edge = (_node(r, c), _node(nr, nc))
                    edges.append(edge)
                    factors.append(DiscreteFactor(list(edge), [num_classes, num_classes], psi_pair))
    model.add_edges_from(edges)
    model.add_factors(*factors)

    bp = BeliefPropagation(model)
    try:
        result = bp.map_query(variables=nodes, show_progress=False)
    except TypeError:  # older pgmpy without show_progress
        result = bp.map_query(variables=nodes)

    grid = np.zeros((h, w), dtype=np.int64)
    for r in range(h):
        for c in range(w):
            grid[r, c] = int(keep[int(result[_node(r, c)])])  # map reduced -> original VOC id
    logging.info("pgmpy belief propagation MAP labels (VOC ids):\n%s", grid)
    return {"map_grid": grid.tolist(), "classes_kept": [int(c) for c in keep]}


def crosscheck_with_project_bp(unary_block: np.ndarray, smoothness_lambda: float) -> dict:
    """Run this project's own loopy BP on the same patch for comparison."""

    num_classes = unary_block.shape[-1]
    pairwise = np.full((num_classes, num_classes), smoothness_lambda, dtype=np.float32)
    np.fill_diagonal(pairwise, 0.0)
    bp = LoopyBeliefPropagation(unary=unary_block.astype(np.float32), pairwise=pairwise, max_iter=10)
    grid = bp.run().prediction.astype(np.int64)
    logging.info("Project grid loopy BP MAP labels:\n%s", grid)
    return {"map_grid": grid.tolist()}


def run_pgmpy_demo(patch_size: int = 3, inference_size: int = 64) -> dict:
    """Run the full pgmpy factor-operations + belief-propagation demonstration."""

    setup_logging(CONFIG.results_dir / "logs" / "pgmpy_demo.log")
    logging.info("Building a %dx%d MRF patch from real handcrafted unary potentials.", patch_size, patch_size)
    unary_block, smoothness_lambda = _patch_unary_energies(patch_size, inference_size)

    payload: dict = {
        "patch_size": patch_size,
        "num_classes": int(unary_block.shape[-1]),
        "smoothness_lambda": float(smoothness_lambda),
    }

    payload["factor_operations"] = demonstrate_factor_operations(unary_block, smoothness_lambda)

    try:
        payload["pgmpy_belief_propagation"] = pgmpy_belief_propagation_map(unary_block, smoothness_lambda)
    except Exception as exc:  # noqa: BLE001 - keep the demo resilient to pgmpy API drift
        logging.warning("pgmpy BeliefPropagation failed (%s); factor operations above still ran.", exc)
        payload["pgmpy_belief_propagation"] = {"error": str(exc)}

    payload["project_loopy_bp"] = crosscheck_with_project_bp(unary_block, smoothness_lambda)

    pg = payload.get("pgmpy_belief_propagation", {})
    if "map_grid" in pg:
        agree = np.array_equal(np.array(pg["map_grid"]), np.array(payload["project_loopy_bp"]["map_grid"]))
        payload["pgmpy_vs_project_bp_agree"] = bool(agree)
        logging.info("pgmpy MAP vs project loopy BP MAP agree: %s", agree)

    out_path = CONFIG.results_dir / "pgmpy_demo.json"
    save_json(payload, out_path)
    logging.info("Saved pgmpy demo summary to %s", out_path)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--patch-size", type=int, default=3)
    parser.add_argument("--inference-size", type=int, default=64)
    args = parser.parse_args()
    run_pgmpy_demo(patch_size=args.patch_size, inference_size=args.inference_size)


if __name__ == "__main__":
    main()
