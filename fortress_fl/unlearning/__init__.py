"""Federated unlearning and model governance for FORTRESS-FL."""

from .provenance import (ProvenanceLedger, ConsentRegistry, sign_certificate,
                         verify_certificate, verify_merkle_proof, check_commit_before_reveal)
from .models import LinearModel, MLPModel
from .system import UnlearnableFL, UnlearnRequest, CostModel, ShardedFL
from .canary import (plant_canaries, commit_manifests, cohort_diffs, make_gaussian_pairs,
                     regenerate_manifest, fold_manifests, fold_seed, make_fold_pairs,
                     fold_seeded_manifest)
from .recovery import incremental_certified_recovery, select_entangled, entanglement_scores, early_stopped_retrain, device_energy_j, participation_counts
from .real_twins import plant_real_twins
from .power import calibrate_canaries, WaveScheduler, simulate_scheduler
from .certify import certify_model, verify_then_escalate
from .sealed import (sealed_audit, sealed_icr, canary_scrub, adaptive_scrub_attack,
                     per_client_alarm, partial_wave_theta)
from .escrow import SeedEscrow, FoldEscrow, share_secret, reconstruct_secret, new_seed
from . import commit_ec
from . import data, verification

__all__ = ["ProvenanceLedger", "ConsentRegistry", "sign_certificate",
           "verify_certificate", "verify_merkle_proof", "UnlearnableFL",
           "LinearModel", "MLPModel", "UnlearnRequest", "CostModel", "ShardedFL", "plant_canaries", "commit_manifests", "cohort_diffs", "certify_model", "verify_then_escalate", "incremental_certified_recovery", "early_stopped_retrain", "device_energy_j", "participation_counts", "select_entangled", "plant_real_twins", "make_gaussian_pairs", "regenerate_manifest", "fold_manifests", "fold_seed", "make_fold_pairs", "fold_seeded_manifest", "check_commit_before_reveal", "sealed_audit", "sealed_icr", "canary_scrub", "adaptive_scrub_attack", "per_client_alarm", "partial_wave_theta", "SeedEscrow", "FoldEscrow", "share_secret", "reconstruct_secret", "new_seed", "commit_ec", "calibrate_canaries", "WaveScheduler", "simulate_scheduler", "data", "verification"]
from .recovery import random_subset, select_clients
from .fl_baselines import fedrecovery, federaser, fedrecover, sifu_lite, lbfgs_hvp
from .athena import plant_triggers, trigger_success, athena_verify
__all__ += ["random_subset", "select_clients", "fedrecovery", "federaser", "fedrecover",
            "sifu_lite", "lbfgs_hvp", "plant_triggers", "trigger_success", "athena_verify"]
