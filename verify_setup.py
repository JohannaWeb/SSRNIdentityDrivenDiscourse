import torch
from idds.model import IDDSModel
from idds.state_machine import IDDSStateMachine, DiscourseMetrics, IDDSState
from idds.utils import TextProcessor

def test_inference_and_logic():
    print("Testing IDDS Model and State Machine...")
    
    # 1. Test Model and Processor
    processor = TextProcessor()
    model = IDDSModel()
    model.eval()
    
    sample_text = "I disagree with you entirely on this point."
    inputs = processor.preprocess([sample_text])
    
    with torch.no_grad():
        outputs = model(inputs['input_ids'], inputs['attention_mask'])
    
    print("Model Output Head Shapes:")
    for k, v in outputs.items():
        print(f"  {k}: {v.shape}")
    
    # 2. Test State Machine
    state_machine = IDDSStateMachine()
    metrics = DiscourseMetrics(
        state=IDDSState.DISAGREEMENT,
        d_flag=True,
        topic_multiplier=1.5
    )
    
    p_e = state_machine.calculate_escalation_probability(metrics)
    print(f"Sample P(E) for Disagreement: {p_e:.4f}")
    
    assert 0 <= p_e <= 1
    print("Verification Successful!")

if __name__ == "__main__":
    try:
        test_inference_and_logic()
    except Exception as e:
        print(f"Verification Failed: {e}")
