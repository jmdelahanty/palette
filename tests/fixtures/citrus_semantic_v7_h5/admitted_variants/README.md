# Semantic v7 ADMITTED variants

Five more ADMITTED files from the GPU harness case
`v7_admitted_variant_fixtures` (same synthetic 120 Hz rig, fish-free), each
exercising a path the single admitted witness does not: a chasing sham, a
chase ended by SESSION_END (Arena::Stop writes the chaser's end object with
reason `SESSION_ENDED`), a kind-2 behavior episode, a Bernoulli schedule
(SCHEDULE_PLANNED chaser_index -1, n_chases 0, no onsets), and two CHASER
steps. `manifest.json` lists each file's sha256 and what it exercises;
`tools/generate_v7_h5_fixtures.py check-variants` regenerates them.
