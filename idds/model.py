import torch
import torch.nn as nn
from transformers import AutoModel, AutoConfig

class IDDSModel(nn.Module):
    def __init__(self, model_name: str = "distilbert-base-uncased", num_states: int = 8):
        super(IDDSModel, self).__init__()
        self.config = AutoConfig.from_pretrained(model_name)
        self.transformer = AutoModel.from_pretrained(model_name)
        
        hidden_size = self.config.hidden_size
        
        # Head 1: Discourse State (1-8)
        self.state_head = nn.Linear(hidden_size, num_states)
        
        # Head 2: Identity Activation (Personal, Ideological, Group) - Multi-label binary
        self.identity_head = nn.Linear(hidden_size, 3)
        
        # Head 3: Flags (D_flag, MPF_flag) - Binary
        self.flag_head = nn.Linear(hidden_size, 2)
        
        self.dropout = nn.Dropout(0.1)

    def forward(self, input_ids, attention_mask):
        outputs = self.transformer(input_ids=input_ids, attention_mask=attention_mask)
        # DistilBERT doesn't have pooler_output, use the first token (CLS)
        pooled_output = outputs[0][:, 0, :] # (batch, hidden_size)
        pooled_output = self.dropout(pooled_output)
        
        state_logits = self.state_head(pooled_output)
        identity_logits = self.identity_head(pooled_output) # (batch, 3)
        flag_logits = self.flag_head(pooled_output) # (batch, 2)
        
        return {
            "state_logits": state_logits,
            "identity_logits": identity_logits,
            "flag_logits": flag_logits
        }

    @classmethod
    def from_pretrained_weights(cls, model_name: str, weights_path: str = None):
        # Placeholder for loading trained weights
        model = cls(model_name)
        if weights_path:
            model.load_state_dict(torch.load(weights_path))
        return model
