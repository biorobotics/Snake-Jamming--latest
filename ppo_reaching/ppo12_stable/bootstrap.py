"""Locate the portable runtime without lab-specific paths."""
import hashlib
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
RUNTIME = HERE.parent
sys.path.insert(0, str(RUNTIME))
sys.path.insert(0, str(HERE))
os.environ.setdefault("SNAKE_PPO_BASE", str(RUNTIME / "robot_env"))
DEFAULT_CONFIG = HERE / "config.json"
DEFAULT_CHECKPOINT = HERE / "checkpoints/ppo12_stable.zip"
DEFAULT_INITIAL = HERE / "checkpoints/initial_4nm_success.zip"
JOINT_LIMITS = RUNTIME / "configs/joint_limits.json"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_config(path=DEFAULT_CONFIG):
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    assert config["reward"]["action"] == 0.
    assert config["reward"]["smoothness"] == .0005
    assert config["torque_limit_nm"] == 2. and config["mesh_only_collision"]
    assert config["obstacle_clearance"]["weight"] == 0.
    assert config["closing_speed"]["mode"] == "approach"
    return config


def verify_checkpoint(path):
    path = Path(path).resolve()
    if path == DEFAULT_CHECKPOINT.resolve():
        provenance = json.loads((HERE / "PROVENANCE.json").read_text())
        if sha256(path) != provenance["checkpoint_sha256"]:
            raise ValueError("Bundled PPO1.2 checkpoint checksum mismatch")


def verify_assets():
    import snake_env
    provenance = json.loads((HERE / "PROVENANCE.json").read_text())
    paths = {
        "archived_base.xml": snake_env.ASSETS / "archived_base.xml",
        "ReU_Mesh.STL": RUNTIME.parent / "mujoco_sim/assets/REU_Snake/Mesh/ReU_Mesh.STL",
    }
    for name, path in paths.items():
        if sha256(path) != provenance["asset_sha256"][name]:
            raise ValueError(f"PPO1.2 reference asset mismatch: {name}")
