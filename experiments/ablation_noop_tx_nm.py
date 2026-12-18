"""Do-nothing ablation of setting T in the uniform no-month environment (analysis-plan amendment 4).
The ablation runs no learned controller (a(lambda) = lambda * a_anchor), so removing `month` from the observation
cannot change it; it is rerun in the no-month environment only so that every T file comes from the same environment
builder, and the result is compared with results_tx/ablation_noop_T.json (expected identical).

Run: python experiments/ablation_noop_tx_nm.py --output_dir ~/hcsg/results_tx_nm   (needs rolling_T_seed0.json there)
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
import nomonth_eval_tx as nme  # noqa: E402
import rolling_eval_tx as rtx  # noqa: E402

rtx.make_env = nme.make_env      # rtx.make_eval_env, imported by ablation_noop_tx, now builds no-month envs
import ablation_noop_tx  # noqa: E402

if __name__ == "__main__":
    ablation_noop_tx.main()
