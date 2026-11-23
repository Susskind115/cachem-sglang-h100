"""Serializable configuration for the selected Deferix integration path."""

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path


@dataclass(frozen=True)
class DeferixConfig:
    recovery_cost_path: str
    prefill_cost_path: str
    chain_cost_path: str
    observation_output: str | None = None
    state_prior_mode: str = "tail"
    state_prior_strength: float = 2.0
    demand_mode: str = "frequency"
    demand_strength: float = 4.0
    position_bins: int = 16
    length_bins: int = 4
    local_state_cap: int = 4
    state_planner: str = "linear_hull"
    natural_state_capacity: int = 64
    tree_node_promote: bool = False
    tree_node_state_spacing: int = 0
    tree_state_management: str = "legacy"
    prefill_stream_before_cache: bool = False
    factor_eviction: str = "lru"
    factor_lfu_halving_restores: int = 1024
    factor_reclaim_log: bool = False
    factor_lease_log: bool = False
    shared_pool_eviction: str = "partition"
    value_prefill_us: float = 22.68
    value_replay_us: float = 2.0
    value_state_prior: float = 0.5
    reclaim_context: str = "reuse_candidates_eligible"
    tail_headroom_pages: int = 8
    cold_strength: float = 1.0
    cold_branch_coverage: bool = False
    reclaim_change_journal: bool = False
    reclaim_change_consumer: bool = False
    reclaim_selection: str = "bounded_cover"
    shared_lru_reclaim: bool = False
    prefill_batch_policy: str = "baseline"
    prefill_batch_replay_path: str | None = None
    prefill_batch_replay_hold_continuations: bool = False
    prefill_tiny_extend_tokens: int = 256
    prefill_fixed_batch_ms: float = 19.34
    prefill_marginal_ms_per_token: float = 0.020292
    prefill_split_min_saving_ms: float = 10.0
    accepted_plan_install: str = "async"
    factor_capture_policy: str = "full"
    factor_suffix_ratio: float = 0.25
    factor_suffix_estimator: str = "static"
    factor_suffix_max_tokens: int = 0
    factor_suffix_reclaim_for_novel: bool = True
    accepted_plan_sync_wait_ms: float = 50.0
    profile: str = "selected-v1"
    fcfs_prefix_lookup: str = "baseline"
    batch_protected_insert: bool = False
    suffix_capture_lookup: str = "baseline"

    def __post_init__(self):
        if self.suffix_capture_lookup not in ("baseline", "admission"):
            raise ValueError("Unknown suffix capture lookup")
        if self.suffix_capture_lookup == "admission" and self.factor_capture_policy != "state_suffix":
            raise ValueError("Admission capture lookup requires the suffix store")
        if type(self.batch_protected_insert) is not bool:
            raise ValueError("batch_protected_insert must be boolean")
        if self.fcfs_prefix_lookup not in ("baseline", "shadow", "light"):
            raise ValueError("Unknown fcfs-prefix lookup")
        if self.fcfs_prefix_lookup != "baseline" and self.factor_capture_policy != "state_suffix":
            raise ValueError("Light fcfs-prefix lookup requires State/suffix routes")
        if self.factor_suffix_estimator not in ("static", "adaptive_min", "adaptive_max"):
            raise ValueError("Unknown suffix tail estimator")
        if self.factor_suffix_estimator != "static" and (
                self.factor_capture_policy != "state_suffix" or self.factor_suffix_max_tokens):
            raise ValueError("Adaptive tails require state_suffix with no fixed cap")
        if type(self.factor_suffix_reclaim_for_novel) is not bool:
            raise ValueError("Factor suffix reclaim-for-novel must be boolean")
        if type(self.factor_suffix_max_tokens) is not int or (
                self.factor_suffix_max_tokens != 0 and self.factor_suffix_max_tokens < 64):
            raise ValueError("Factor suffix cap must be zero or at least 64 tokens")
        if self.factor_capture_policy not in ("full", "state_suffix"):
            raise ValueError("Unknown Factor capture policy")
        if (isinstance(self.factor_suffix_ratio, bool)
                or not isinstance(self.factor_suffix_ratio, (int, float))
                or not math.isfinite(self.factor_suffix_ratio)
                or not 0 < self.factor_suffix_ratio <= 1):
            raise ValueError("Factor suffix ratio must be in (0, 1]")
        if self.factor_capture_policy == "state_suffix" and (
                self.state_planner != "tree_node" or self.tree_state_management != "events"
                or self.reclaim_selection != "tree_lru_tail" or self.reclaim_context != "reference"
                or self.shared_pool_eviction != "value" or self.factor_eviction != "lfu"):
            raise ValueError("State suffix capture requires the tree event/value profile")
        if type(self.prefill_stream_before_cache) is not bool:
            raise ValueError("Prefill stream-before-cache must be boolean")
        if self.prefill_stream_before_cache and self.tree_state_management != "events":
            raise ValueError("Prefill stream-before-cache requires tree events")
        if type(self.prefill_batch_replay_hold_continuations) is not bool:
            raise ValueError("Replay continuation hold must be boolean")
        if self.prefill_batch_replay_hold_continuations and self.prefill_batch_policy != "replay":
            raise ValueError("Replay continuation hold requires replay policy")
        if type(self.cold_branch_coverage) is not bool:
            raise ValueError("Cold branch coverage must be boolean")
        if type(self.reclaim_change_journal) is not bool:
            raise ValueError("Reclaim change journal must be boolean")
        if type(self.factor_reclaim_log) is not bool:
            raise ValueError("Factor reclaim log must be boolean")
        if type(self.factor_lease_log) is not bool:
            raise ValueError("Factor lease log must be boolean")
        if type(self.reclaim_change_consumer) is not bool:
            raise ValueError("Reclaim change consumer must be boolean")
        if self.profile != "selected-v1":
            raise ValueError("Unsupported Deferix profile")
        if self.state_prior_mode not in ("none", "tail") or self.demand_mode != "frequency":
            raise ValueError("Selected Deferix requires frequency demand and a supported State prior")
        for value in (self.state_prior_strength, self.demand_strength, self.cold_strength):
            if isinstance(value, bool) or not math.isfinite(value) or value < 0:
                raise ValueError("Deferix strengths must be finite and nonnegative")
        for value in (self.position_bins, self.length_bins, self.local_state_cap):
            if type(value) is not int or value <= 0:
                raise ValueError("Deferix bins and local capacity must be positive integers")
        if self.reclaim_selection not in (
            "sequential", "satisfying", "bounded_cover", "tree_lru", "tree_lru_tail"):
            raise ValueError("Unsupported Deferix reclaim selection")
        if self.state_planner not in ("linear_hull", "natural_tree", "tree_node"):
            raise ValueError("Unsupported Deferix State planner")
        if (
            type(self.natural_state_capacity) is not int
            or self.natural_state_capacity <= 0
        ):
            raise ValueError("Natural-tree State capacity must be a positive integer")
        if self.tree_state_planning and self.reclaim_selection != "tree_lru_tail":
            raise ValueError("Tree State planning requires tree-LRU tail Factor reclaim")
        if type(self.tree_node_promote) is not bool:
            raise ValueError("Tree-node promotion must be boolean")
        if self.tree_node_promote and self.state_planner != "tree_node":
            raise ValueError("Tree-node promotion requires tree-node State planning")
        if type(self.tree_node_state_spacing) is not int or self.tree_node_state_spacing < 0:
            raise ValueError("Tree-node State spacing must be a nonnegative integer")
        if self.tree_node_state_spacing and self.state_planner != "tree_node":
            raise ValueError("Tree-node State spacing requires tree-node State planning")
        if self.tree_state_management not in ("legacy", "events"):
            raise ValueError("Unsupported tree State management")
        if self.tree_state_management == "events" and (
                self.state_planner != "tree_node" or self.cold_branch_coverage):
            raise ValueError("Tree events require tree-node placement without demand valuation")
        if self.factor_eviction not in ("lru", "lfu"):
            raise ValueError("Unsupported Factor eviction order")
        if self.factor_eviction == "lfu" and self.reclaim_selection != "tree_lru_tail":
            raise ValueError("Factor LFU requires tree-LRU tail Factor reclaim")
        if (type(self.factor_lfu_halving_restores) is not int
                or self.factor_lfu_halving_restores <= 0):
            raise ValueError("Factor LFU halving interval must be a positive integer")
        if self.shared_pool_eviction not in ("partition", "value"):
            raise ValueError("Unsupported shared-pool eviction")
        if self.value_eviction and (
                self.state_planner != "tree_node" or self.factor_eviction != "lfu"):
            raise ValueError("Shared-pool value eviction requires tree-node States and Factor LFU")
        for value in (self.value_prefill_us, self.value_replay_us, self.value_state_prior):
            if isinstance(value, bool) or not math.isfinite(value) or value < 0:
                raise ValueError("Shared-pool value costs must be finite and nonnegative")
        if self.value_prefill_us <= self.value_replay_us:
            raise ValueError("Shared-pool value eviction needs prefill dearer than replay")
        if type(self.shared_lru_reclaim) is not bool:
            raise ValueError("Shared-LRU reclaim must be boolean")
        if self.shared_lru_reclaim and self.state_planner != "natural_tree":
            raise ValueError("Shared-LRU reclaim requires natural-tree State planning")
        if self.shared_lru_reclaim and self.factor_eviction != "lru":
            raise ValueError("Shared-LRU reclaim orders Factors by its own ticks")
        if self.reclaim_selection == "tree_lru":
            if self.reclaim_context != "reference" or self.tail_headroom_pages != 0:
                raise ValueError("Tree-LRU reclaim requires the reference context without tail trimming")
        elif self.reclaim_selection == "tree_lru_tail":
            if self.reclaim_context != "reference" or self.tail_headroom_pages != 8:
                raise ValueError("Tree-LRU tail reclaim requires the reference context and tail8")
        elif (self.reclaim_context != "reuse_candidates_eligible"
              or self.tail_headroom_pages != 8):
            raise ValueError("Selected Deferix retains eligible candidate reuse and tail8")
        if self.prefill_batch_policy not in ("baseline", "shadow", "split", "replay"):
            raise ValueError("Unsupported Deferix prefill batch policy")
        if self.prefill_batch_policy == "replay":
            if not isinstance(self.prefill_batch_replay_path, str) or not self.prefill_batch_replay_path:
                raise ValueError("Replay prefill composition requires a replay path")
            if not Path(self.prefill_batch_replay_path).is_file():
                raise ValueError("Replay prefill batch path does not exist")
        elif self.prefill_batch_replay_path is not None:
            raise ValueError("Prefill replay path requires replay mode")
        if self.accepted_plan_install not in ("async", "sync"):
            raise ValueError("Unsupported Deferix accepted-plan install mode")
        for value in (self.prefill_tiny_extend_tokens,):
            if type(value) is not int or value <= 0:
                raise ValueError("Deferix tiny prefill threshold must be positive")
        for value in (
            self.prefill_fixed_batch_ms,
            self.prefill_marginal_ms_per_token,
            self.prefill_split_min_saving_ms,
            self.accepted_plan_sync_wait_ms,
        ):
            if isinstance(value, bool) or not math.isfinite(value) or value < 0:
                raise ValueError("Deferix prefill/install timing parameters must be finite and nonnegative")
        if self.local_state_cap not in (4, 8):
            raise ValueError("Selected Deferix supports only the four- or eight-State local menu cap")
        for path in (self.recovery_cost_path, self.prefill_cost_path, self.chain_cost_path):
            if not isinstance(path, str) or not path:
                raise ValueError("Deferix cost paths must be explicit")

    @property
    def tree_state_planning(self):
        """Natural-tree and tree-node share the synchronous tree State pipeline."""
        return self.state_planner in ("natural_tree", "tree_node")

    @property
    def tree_node_restore_promotion(self):
        """Tree-node restore may materialize this batch's candidates on its replay.

        P1 promotion or spacing (which can move a candidate onto the replay)."""
        return self.state_planner == "tree_node" and (
            self.tree_node_promote or self.tree_node_state_spacing > 0)

    @property
    def value_eviction(self):
        """States and Factors compete in the shared pool by per-frame value.

        One GreedyDual priority per frame: the inflation level at the last use
        plus the accumulated saving (us) divided by the frames held. Under
        pressure the lower priority yields, whichever type it is.
        """
        return self.shared_pool_eviction == "value"

    @classmethod
    def load(cls, path):
        source = Path(path).resolve()
        data = json.loads(source.read_text())
        for key in (
            "recovery_cost_path", "prefill_cost_path", "chain_cost_path",
            "observation_output", "prefill_batch_replay_path",
        ):
            if data.get(key) is not None:
                value = Path(data[key])
                data[key] = str(value if value.is_absolute() else source.parent / value)
        return cls(**data)

    def planner_settings(self):
        from .planner_worker import PlannerSettings

        fields = asdict(self)
        return PlannerSettings(**{key: fields[key] for key in PlannerSettings.__dataclass_fields__})

    def demand_config(self):
        from sglang.srt.mem_cache.convreplay_demand_posterior import DemandPosteriorConfig

        return DemandPosteriorConfig(mode=self.demand_mode, strength=self.demand_strength,
                                     position_bins=self.position_bins, length_bins=self.length_bins)

    def validate_server(self, args):
        expected = dict(enable_convreplay_online_planner=True,
                        convreplay_online_async_planner=True,
                        convreplay_online_state_only=True,
                        convreplay_online_planner_policy="unified",
                        convreplay_online_global_allocator="dp",
                        convreplay_state_capture="leftsnap",
                        disable_overlap_schedule=True)
        for key, value in expected.items():
            if getattr(args, key, None) != value:
                raise ValueError(f"Selected Deferix requires {key}={value!r}")
        if getattr(args, "convreplay_online_ab_cost_path", None) is None:
            raise ValueError("Selected Deferix requires the A/B calibration path")
        if self.tree_state_planning:
            materialized_capacity = int(args.convreplay_materialized_state_capacity)
            shared_capacity = int(args.convreplay_full_factor_shared_budget)
            if self.natural_state_capacity > min(materialized_capacity, shared_capacity):
                raise ValueError(
                    "Tree State capacity exceeds the materialized shared budget"
                )
