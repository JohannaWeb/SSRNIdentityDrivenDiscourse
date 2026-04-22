import argparse
import os
import torch
from idds.reddit_client import RedditClient
from idds.model import IDDSModel
from idds.state_machine import IDDSStateMachine, DiscourseMetrics, IdentityActivation, IDDSState
from idds.utils import TextProcessor, format_report

def main():
    parser = argparse.ArgumentParser(description="IDDS 2.1 Discourse Analysis")
    parser.add_argument("--url", type=str, help="Reddit thread URL to analyze")
    parser.add_argument("--query", type=str, help="Search query if URL is not provided")
    parser.add_argument("--model", type=str, default="distilbert-base-uncased", help="Transformer model name")
    parser.add_argument("--weights", type=str, default=None, help="Path to trained checkpoint (.pt)")
    args = parser.parse_args()

    # 1. Initialize components
    client = RedditClient()
    processor = TextProcessor(args.model)
    model = IDDSModel.from_pretrained_weights(args.model, args.weights)
    model.eval()
    state_machine = IDDSStateMachine()

    # 2. Fetch data
    if args.url:
        thread = client.fetch_thread(args.url)
    elif args.query:
        threads = client.search_and_fetch(args.query, limit=1)
        if not threads:
            print("No threads found.")
            return
        thread = threads[0]
    else:
        print("Please provide --url or --query")
        return

    print(f"Analyzing thread: {thread['title']}...")

    # 3. Process and Infer
    # Note: In a production setting, we would batch this.
    analysis_results = []
    
    with torch.no_grad():
        for i, comment in enumerate(thread['comments']):
            inputs = processor.preprocess([comment['text']])
            outputs = model(inputs['input_ids'], inputs['attention_mask'])
            
            # Map logits to IDDS entities (Simplified for demonstration)
            state_idx = torch.argmax(outputs['state_logits'], dim=1).item()
            state = IDDSState(state_idx + 1)
            
            identity_scores = torch.sigmoid(outputs['identity_logits']).squeeze().tolist()
            identity = IdentityActivation(
                personal=identity_scores[0],
                ideological=identity_scores[1],
                group=identity_scores[2]
            )
            
            flag_scores = torch.sigmoid(outputs['flag_logits']).squeeze().tolist()
            d_flag = flag_scores[0] > 0.5
            mpf_flag = flag_scores[1] > 0.5
            
            # 4. State Machine Metrics
            metrics = DiscourseMetrics(
                state=state,
                d_flag=d_flag,
                mpf_flag=mpf_flag,
                identity=identity,
                topic_multiplier=1.2 # Example static multiplier
            )
            
            p_e = state_machine.calculate_escalation_probability(metrics)
            
            analysis_results.append({
                "state": state,
                "identity": identity,
                "d_flag": d_flag,
                "mpf_flag": mpf_flag,
                "p_e": p_e
            })

    # 5. Output Report
    report = format_report(thread, analysis_results)
    print(report)

if __name__ == "__main__":
    main()
