Per-run output files of the second-revision experiments (one JSON per setting, seed, configuration and target, with
the logs of the runs), from which the summaries in results_rev2/ are computed. Model checkpoints are not included.
The archive is stored in two parts:

  cat rev2_raw_results.tar.gz.part0 rev2_raw_results.tar.gz.part1 > rev2_raw_results.tar.gz
  sha256sum -c SHA256SUMS            # first line: the reassembled archive
  tar xzf rev2_raw_results.tar.gz    # -> rev2/chained (realised-state sweeps), rev2/offline, rev2/mpc_v2 (MPC
                                     #    rollouts and realised-state runs), rev2/obsfix/{counterfactual,chained}
                                     #    (corrected-observation SAC)

Paths of the compute directory inside the files are written relative to the repository root.
