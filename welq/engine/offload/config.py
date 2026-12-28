from __future__ import annotations
from dataclasses import dataclass
import os


@dataclass
class OffloadConfig:
    mode: str = 'none'                 # none | auto | hybrid | pcie | disk
    vram_budget_gb: float | None = None
    ram_budget_gb: float | None = None
    cpu_threads: int = 0
    prefill_head_alias: bool = False
    engram_direct_io: bool = False
    experts_path: str | None = None
    admit_margin: float = 0.0
    decay: float = 0.97
    policy: str | None = None

    def active(self) -> bool:
        return self.mode not in ('none', '', None)

    @property
    def budget_bytes(self) -> int | None:
        if self.vram_budget_gb is None:
            return None
        return int(float(self.vram_budget_gb) * 2**30)

    @property
    def ram_budget_bytes(self) -> int | None:
        if self.ram_budget_gb is None:
            return None
        return int(float(self.ram_budget_gb) * 2**30)


def add_offload_args(ap):
    ap.add_argument('--offload', choices=['none', 'auto', 'hybrid', 'pcie', 'disk', 'tiered'], default='auto',
                    help='Expert offload mode: none=full VRAM, auto/pcie/hybrid/disk/tiered')
    ap.add_argument('--vram-budget-gb', type=float, default=None,
                    help='VRAM budget in GiB for --offload (auto selects none if model fits)')
    ap.add_argument('--ram-budget-gb', type=float, default=None,
                    help='Pinned host RAM budget in GiB for offloaded expert arena')
    ap.add_argument('--offload-cpu-threads', type=int, default=0,
                    help='P-core CPU threads for hybrid CPU GEMV (0 = all detected P-core threads)')
    ap.add_argument('--prefill-head-alias', action='store_true',
                    help='Keep lm_head in pinned RAM during offloaded prefill and alias GPU buffer for final logits')
    ap.add_argument('--engram-direct-io', action='store_true',
                    help='Use true O_DIRECT reads for --engram-offload nvme (4 KiB aligned reusable buffer)')
    ap.add_argument('--offload-experts', default=None,
                    help='Optional Tier-3 .experts pack path for --offload disk (or $WELQ_OFFLOAD_EXPERTS)')
    ap.add_argument('--offload-admit-margin', type=float, default=0.0,
                    help='Adaptive cache admission score margin')
    ap.add_argument('--offload-policy', choices=['adaptive', 'static'], default=None,
                    help='Offload cache policy (default adaptive; static freezes seeded owner map)')
    return ap


def config_from_args(args, engram_offload=None) -> OffloadConfig:
    mode = str(getattr(args, 'offload', 'none') or 'none')
    if mode == 'auto' and getattr(args, 'vram_budget_gb', None) is None:
        # no explicit budget: auto behaves as none unless engine decides model does not fit
        pass
    exp = getattr(args, 'offload_experts', None) or os.environ.get('WELQ_OFFLOAD_EXPERTS')
    return OffloadConfig(
        mode=mode,
        vram_budget_gb=getattr(args, 'vram_budget_gb', None),
        ram_budget_gb=getattr(args, 'ram_budget_gb', None),
        cpu_threads=int(getattr(args, 'offload_cpu_threads', 0) or 0),
        prefill_head_alias=bool(getattr(args, 'prefill_head_alias', False)),
        engram_direct_io=bool(getattr(args, 'engram_direct_io', False)),
        experts_path=exp,
        admit_margin=float(getattr(args, 'offload_admit_margin', 0.0) or 0.0),
        policy=getattr(args, 'offload_policy', None),
    )
