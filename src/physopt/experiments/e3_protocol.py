"""The E-0014 launch plan and checks of the actual execution environment."""

from __future__ import annotations

import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

import yaml

from physopt import doctor
from physopt.data.manifest import fingerprint, load_manifest, sha256_file, version_dir
from physopt.experiments.runspec import RunSpec, load_runspec

ROOT = Path(__file__).resolve().parents[3]
ARMS_PATH = ROOT / "src/physopt/configs/e3/arms.yaml"
DATA_MANIFEST = ROOT / "src/physopt/configs/data/v1.json"
DATA_FINGERPRINT = "4285c08cfa03f71d33a451cbe99a9847be44c2780b700da51f65c10b384dc70b"
EO_COMMIT = "78d0548380adb01fcb62455dff0586c5b7a4a32e"
VENDOR_COMMIT = "7c5c66a7bbb36efcd8f036b931fc2018c8cc1f7d"
PROFILES = ("miyabi", "cpu-contract", "l4-smoke")
PRODUCTION_CONFIGS = {
    "dense42m": "l4_dense42m_adamw_torch",
    "dense110m": "l4_dense110m_adamw_torch",
    "m67_hash": "l4_moe_m67_hash_muon_eo_stock",
}
CPU_CONFIGS = {
    "dense42m": "cpu_dense_tiny32k_adamw_torch",
    "m67_hash": "cpu_moe_tiny32k_hash_muon_eo_stock",
}


class InvalidRun(ValueError):
    """Missing measurement, wrong launch, or an invalid run."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise InvalidRun(message)


def arms() -> dict[str, dict]:
    return {arm["name"]: arm for arm in yaml.safe_load(ARMS_PATH.read_text())["arms"]}


@dataclass(frozen=True)
class Plan:
    arm: str
    seed: int
    profile: str
    split: str
    config: dict

    @property
    def kind(self) -> str:
        return self.config["kind"]

    @property
    def role(self) -> str | None:
        return self.config.get("role")

    @property
    def case(self) -> str | None:
        return self.config.get("case")

    @property
    def world(self) -> int:
        return self.config["world_size"]

    @property
    def device(self) -> str:
        return "cpu" if self.profile == "cpu-contract" else "cuda"

    @property
    def warmup(self) -> int:
        return self.config.get("warmup", 0)

    @property
    def steps(self) -> int:
        return self.warmup + self.config.get("steps", 0)

    @property
    def pair(self) -> str:
        return self.arm.split("_", 1)[0]


def make_plan(arm: str, seed: int, profile: str) -> Plan:
    arm_spec = arms()[arm]
    require(seed in arm_spec["seeds"] and profile in PROFILES, "unknown seed or profile")
    config = dict(arm_spec["config"])
    if profile == "cpu-contract":
        require(config["kind"] in {"doctor", "pair"}, "CPU profile is for pair contracts")
        if config["kind"] == "pair":
            config["steps"] = 3
    if profile == "l4-smoke":
        require(config["world_size"] == 1, "L4 smoke requires one GPU")
        if config["kind"] == "timing":
            config.update(warmup=1, steps=2)
        elif config["kind"] == "pair":
            config["steps"] = 3
    return Plan(arm, seed, profile, arm_spec["split"], config)


def runspec(plan: Plan) -> RunSpec:
    configs = CPU_CONFIGS if plan.device == "cpu" else PRODUCTION_CONFIGS
    config = ROOT / "src/physopt/configs/e2_ready" / f"{configs[plan.case]}.yaml"
    seq, batch = (1024, 16) if plan.profile == "miyabi" else (128, 8)
    microbatch = 4 if plan.profile == "miyabi" else 2
    if plan.kind == "timing" and plan.profile == "miyabi" and plan.case == "dense42m":
        microbatch = 8
    tokens = plan.steps * seq * batch
    overrides = [
        f"experiment.tag=e3-{plan.arm}",
        "experiment.stage=E3",
        f"experiment.seed={plan.seed}",
        f"data.manifest={DATA_MANIFEST.relative_to(ROOT)}",
        f"data.sequence_length={seq}",
        f"data.global_batch_sequences={batch}",
        f"runtime.microbatch_size={microbatch}",
        f"runtime.backend={'ddp' if plan.world > 1 else 'single'}",
        "runtime.timing=false",
        "runtime.track_update_norm=false",
        "runtime.routing_telemetry=false",
        f"protocol.steps={plan.steps}",
        f"protocol.target_main_tokens={tokens}",
        "protocol.final_checkpoint=false",
        f"resources.max_gpus={plan.world}",
        f"resources.max_main_tokens={tokens}",
    ]
    if plan.kind == "pair":
        overrides.extend(("model.precision=fp32", "runtime.autocast=none"))
        if plan.pair == "muon":
            overrides.extend(
                (
                    "optimizer.matrix.fp32_matmul_prec=highest",
                    "optimizer.owner_rule=layer_round_robin",
                )
            )
    spec = load_runspec(config, overrides)
    require(
        (spec.data.kind, spec.data.domain, spec.data.split) == ("fixed_tokens", "text", "train"),
        "E-3 requires fixed text.train v1",
    )
    require(batch % (microbatch * plan.world) == 0, "incomplete microbatch partition")
    return spec


def check_data() -> str:
    """Verify exactly the four files that the text.train source reads."""
    manifest = load_manifest(DATA_MANIFEST)
    require(
        manifest["version"] == "v1" and fingerprint(manifest) == DATA_FINGERPRINT,
        "unexpected text data manifest",
    )
    base = version_dir(manifest)
    files = manifest["result"]["domains"]["text"]["splits"]["train"]["files"]
    for name in ("tokens", "offsets", "group_idx", "groups"):
        record = files[name]
        path = base / record["path"]
        require(
            path.stat().st_size == record["bytes"] and sha256_file(path) == record["sha256"],
            f"text.train checksum mismatch: {path}",
        )
    return DATA_FINGERPRINT


def git(*args: str) -> str:
    return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True).strip()


def collect_rank(env, backend: str | None, collective_sum: int) -> dict:
    import socket
    import sys
    import time

    report = doctor.collect()
    return {
        "topology": env.describe(),
        "hostname": socket.gethostname(),
        "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
        "process": [os.getpid(), time.time_ns()],
        "actual_backend": backend,
        "collective_sum": collective_sum,
        "lock_blob": git("rev-parse", "HEAD:uv.lock"),
        "lock_sha256": sha256_file(ROOT / "uv.lock"),
        "python_prefix": sys.prefix,
        "doctor": report,
    }


def short_host(name: str) -> str:
    return name.lower().split(".", 1)[0]


def check_topology(plan: Plan, ranks: list[dict], allocation: list[str]) -> None:
    require(len(ranks) == plan.world, "wrong world size")
    expected_backend = None if plan.world == 1 else ("gloo" if plan.device == "cpu" else "nccl")
    hosts = []
    boots = []
    for rank, row in enumerate(ranks):
        topology = row["topology"]
        require(
            (topology["rank"], topology["world_size"], topology["backend"], row["actual_backend"])
            == (rank, plan.world, expected_backend, expected_backend),
            f"rank {rank}: unexpected process group",
        )
        require(
            row["collective_sum"] == sum(range(1, plan.world + 1)),
            f"rank {rank}: collective probe failed",
        )
        host = short_host(row["hostname"])
        rep = row["doctor"]
        require(
            host and host == short_host(rep["hostname"]) and row["boot_id"],
            f"rank {rank}: missing host identity",
        )
        hosts.append(host)
        boots.append(row["boot_id"])
        require(topology["device"].split(":")[0] == plan.device, f"rank {rank}: wrong device")
        require(
            rep["emerging_optimizers"]["commit"] == EO_COMMIT
            and rep["repo"]["vendor_head"] == VENDOR_COMMIT,
            f"rank {rank}: upstream pin mismatch",
        )
        require(bool(re.fullmatch(r"[0-9a-f]{40}", rep["repo"]["commit"])), "missing code commit")
        torch = rep["torch"]
        require(torch["version"].split("+")[0] == "2.12.1", f"rank {rank}: wrong PyTorch version")
        if plan.device == "cuda":
            gpus = rep["gpu"]["devices"]
            name = "GH200" if plan.profile == "miyabi" else "L4"
            require(
                len(gpus) == 1
                and re.search(rf"\b{name}\b", gpus[0]["name"]) is not None
                and gpus[0]["total_memory_bytes"] > 0
                and gpus[0]["index"] == 0
                and topology["device"] == "cuda:0"
                and topology["local_rank"] == 0,
                f"rank {rank}: expected one visible {name} with measured device memory",
            )
            require(
                torch["cuda_available"]
                and torch["cuda_version"] == "13.0"
                and re.fullmatch(r"\d+(\.\d+)+", torch["nccl_version"] or "")
                and torch["distributed_backends"]["nccl"]
                and rep["gpu"]["driver_version"],
                f"rank {rank}: CUDA/driver/NCCL probe incomplete",
            )
        if plan.profile == "miyabi":
            launcher = "mpirun" if plan.world == 2 else "single"
            require(
                rep["cpu"]["arch"] == "aarch64"
                and rep["repo"]["dirty"] is False
                and topology["launcher"] == launcher,
                f"rank {rank}: expected clean aarch64 PBS launch via {launcher}",
            )
            require(
                Path(row["python_prefix"]).name == f"{row['lock_blob'][:12]}-cu130",
                "PBS Python environment must be keyed by the staged uv.lock",
            )
        elif plan.world == 2:
            require(
                topology["launcher"] == "torchrun" and topology["local_rank"] == rank,
                f"rank {rank}: wrong local torchrun placement",
            )
    if plan.profile == "miyabi":
        require(
            len(set(hosts)) == len(set(boots)) == plan.world
            and set(hosts) == {short_host(host) for host in allocation}
            and len(allocation) == plan.world,
            "actual nodes differ from distinct PBS nodes",
        )
    elif plan.world == 2:
        require(len(set(hosts)) == len(set(boots)) == 1, "CPU contract must use one host")


def software_key(rank: dict) -> dict:
    """Same-platform matching leaves individual PBS node identities in the trace."""
    report = rank["doctor"]
    return {
        "lock": rank["lock_sha256"],
        "python": report["python"],
        "arch": report["cpu"]["arch"],
        "torch": report["torch"],
        "gpu": report["gpu"],
        "eo": report["emerging_optimizers"]["commit"],
        "vendor": report["repo"]["vendor_head"],
    }


def pbs_hosts() -> list[str]:
    return os.environ.get("E3_PBS_HOSTS", "").split()
