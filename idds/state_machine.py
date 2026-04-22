import math
from enum import IntEnum
from dataclasses import dataclass
from typing import Dict, List, Optional

class IDDSState(IntEnum):
    NEUTRAL = 1
    DISAGREEMENT = 2
    IDENTITY_ACTIVATION = 3
    PERSONALIZATION = 4
    AD_HOMINEM = 5
    DOGPILE = 6
    THREATS_OF_VIOLENCE = 7
    OFF_MODEL_VIOLENCE = 8

@dataclass
class IdentityActivation:
    personal: float = 0.0
    ideological: float = 0.0
    group: float = 0.0

@dataclass
class DiscourseMetrics:
    state: IDDSState
    d_flag: bool = False
    mpf_flag: bool = False
    identity: IdentityActivation = None
    topic_multiplier: float = 1.0
    
    def __post_init__(self):
        if self.identity is None:
            self.identity = IdentityActivation()

class IDDSStateMachine:
    def __init__(self, weights: Dict[str, float] = None):
        # Default weights derived from IDDS 2.1 placeholder notes
        self.weights = weights or {
            'personal': 1.5,
            'ideological': 2.0,
            'group': 2.5
        }

    def calculate_escalation_probability(self, metrics: DiscourseMetrics) -> float:
        """
        P(E) = σ( Σ ω_i * A_i * D_flag + S * TopicMultiplier )
        """
        d_val = 1.0 if metrics.d_flag else 0.0
        
        identity_sum = (
            self.weights['personal'] * metrics.identity.personal +
            self.weights['ideological'] * metrics.identity.ideological +
            self.weights['group'] * metrics.identity.group
        ) * d_val
        
        # S * TopicMultiplier
        # In 2.1, S is inherent sensitivity. We'll use a fixed value or map it.
        s_val = 1.0 
        total_logits = identity_sum + (s_val * metrics.topic_multiplier)
        
        # Sigmoid function
        return 1 / (1 + math.exp(-total_logits))

    def update_state(self, current_metrics: DiscourseMetrics, new_input_data: Dict) -> DiscourseMetrics:
        """
        Simplified transition logic based on IDDS 2.1
        """
        # This will be replaced by model inference, but here we define the stateful transition logic
        # if D_flag was already set, it stays set unless a "reversibility" condition is met (not yet formalized in 2.1)
        
        # Placeholder for transition logic based on flags and identity activation
        # Logic: 
        # - Neutral -> Disagreement (Sets D_flag=1)
        # - If D_flag=1, Identity Activation -> Personalization -> Ad Hominem -> Dogpile
        # - MPF_flag=1 -> Jumps to Threats of Violence (7)
        
        return current_metrics # Placeholder for now

