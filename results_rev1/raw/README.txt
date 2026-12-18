Per-run output files of the first-revision experiments (one JSON per setting, seed, configuration and target, plus
the logs of the realised-state runs with the Chronos-2 load forecast), from which the summaries in results_rev1/ are
computed (REPRODUCE.md, "Level 2"). Model checkpoints are not included. The archive is stored in two parts:

  cat rev1_raw_results.tar.gz.part0 rev1_raw_results.tar.gz.part1 > rev1_raw_results.tar.gz
  sha256sum -c SHA256SUMS            # first line: the reassembled archive
  tar xzf rev1_raw_results.tar.gz    # -> rev1/ (counterfactual, ladder, chained, chained_split, chained_split_pb,
                                     #    offline, perbuilding, prep, tsfm, weighted) and raw/ (per-building runs)

Paths of the compute directory inside the files are written relative to the repository root.
