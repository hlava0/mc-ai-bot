"""Python bindings for mc-bot-protocol v1.0.0.

Mirrors shared/protocol/rust/src/lib.rs for tooling, analytics, and external scripts.
"""
from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

PROTOCOL_VERSION = "1.0.0"
EMBEDDING_DIM = 64


class CombatRuleset(str, Enum):
    ERA_1_8 = "era1_8"
    ERA_1_9_PLUS = "era1_9_plus"


class BotLifecycleState(str, Enum):
    STARTING = "starting"
    IDLE = "idle"
    CONNECTING = "connecting"
    IN_LOBBY = "in_lobby"
    IN_QUEUE = "in_queue"
    PLAYING = "playing"
    PAUSED = "paused"
    STOPPING = "stopping"
    ERROR = "error"


class RlAlgorithm(str, Enum):
    PPO = "ppo"
    GRPO = "grpo"


@dataclass
class LegitimacyAttestation:
    packet_spoofing_disabled: bool = True
    max_reach_blocks: float = 3.0
    fov_degrees: float = 90.0
    line_of_sight_required: bool = True
    min_reaction_latency_ms: int = 140
    max_reaction_latency_ms: int = 220
    max_cps_cap: float = 14.0
    human_motor_trajectory_enforced: bool = True


@dataclass
class LegitimacyReport:
    compliant: bool = True
    violations_blocked: int = 0
    last_reach_blocks: float = 0.0
    last_target_in_fov: bool = True
    last_target_has_los: bool = True
    human_reaction_ms: float = 175.0
    cps_variance_ok: bool = True


@dataclass
class TelemetryFrame:
    tick: int
    state: str
    hp: float
    absorption: float
    hunger: int
    cps: float
    mean_angular_velocity_deg_s: float
    reaction_latency_ms: float
    hit_accuracy_pct: float
    kills: int
    deaths: int
    kd_ratio: float
    wins: int
    losses: int
    win_rate_pct: float
    active_onnx_version: str
    active_onnx_path: str
    combat_ruleset: str
    active_tactic: str
    decision_rationale: str
    episode_reward: float
    cumulative_reward: float
    replay_buffer_size: int
    position: Tuple[float, float, float]
    yaw_deg: float
    pitch_deg: float
    target_distance: Optional[float]
    active_rule_ids: List[str] = field(default_factory=list)
    active_knowledge_doc_ids: List[str] = field(default_factory=list)
    legitimacy: LegitimacyReport = field(default_factory=LegitimacyReport)


@dataclass
class TrainingTrigger:
    job_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    algorithm: str = RlAlgorithm.PPO.value
    epochs: int = 4
    batch_size: int = 32
    kl_beta: float = 0.05
    ewc_lambda: float = 0.4
    learning_rate: float = 3e-4
    checkpoint_tag: Optional[str] = None
    auto_promote: bool = True


@dataclass
class KnowledgeChunkPayload:
    chunk_id: str
    heading: str
    text: str
    embedding: List[float]
    tags: List[str] = field(default_factory=list)
    relevance_score: float = 1.0


@dataclass
class KnowledgeInjection:
    doc_id: str
    title: str
    chunks: List[KnowledgeChunkPayload]
    replace_existing: bool = True


@dataclass
class ProtocolEnvelope:
    bot_id: str
    payload: Dict[str, Any]
    protocol_version: str = PROTOCOL_VERSION
    message_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    timestamp_ms: int = field(default_factory=lambda: int(time.time() * 1000))

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    @classmethod
    def from_json(cls, raw: str) -> "ProtocolEnvelope":
        data = json.loads(raw)
        return cls(
            protocol_version=data["protocol_version"],
            message_id=data["message_id"],
            bot_id=data["bot_id"],
            timestamp_ms=data["timestamp_ms"],
            payload=data["payload"],
        )
