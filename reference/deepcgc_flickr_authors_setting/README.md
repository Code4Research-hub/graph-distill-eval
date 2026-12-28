# DeepCGC at the authors' Flickr setting — REFERENCE, not a main result
Train sub-graph (44,625 nodes, all their labels), 446 condensed nodes (authors' ratio 0.01), config/flickr.yaml ratio 0.01 generate_adj 1, seed 0, CPU.
Result: runs (3 OT refreshes); the condensed graph has 0 off-diagonal edges (446 isolated nodes). The unmodified original main.py on the same input printed
`#edges: 155` = the 155 diagonal entries our adapter reports (`self_loops_in_original_output`), a cross-check that the adapter matches the original.
One seed, Flickr only. Our pipeline condenses the full graph and fails there; see methods/deepcgc/DOCUMENTATION.md ("Empty clusters on the full graph").
No downstream scores are reported for this graph (it is not comparable with the pipeline's distilled graphs).
