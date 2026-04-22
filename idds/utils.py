from transformers import AutoTokenizer
import torch

class TextProcessor:
    def __init__(self, model_name: str = "distilbert-base-uncased"):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

    def preprocess(self, texts: list, max_length: int = 128):
        return self.tokenizer(
            texts,
            padding="max_length",
            truncation=True,
            max_length=max_length,
            return_tensors="pt"
        )

def format_report(thread_data: dict, analysis_results: list) -> str:
    """
    Formats the analysis results into a human-readable report.
    """
    report = f"IDDS 2.1 Discourse Analysis Report\n"
    report += f"Title: {thread_data['title']}\n"
    report += f"URL: {thread_data['url']}\n"
    report += "="*40 + "\n\n"
    
    for i, (comment, result) in enumerate(zip(thread_data['comments'], analysis_results)):
        report += f"[{i}] Author: {comment['author']}\n"
        report += f"    State: {result['state'].name} (v{result['state'].value})\n"
        report += f"    P(E): {result['p_e']:.4f}\n"
        report += f"    Identity: P:{result['identity'].personal:.1f}, I:{result['identity'].ideological:.1f}, G:{result['identity'].group:.1f}\n"
        report += f"    Flags: D:{result['d_flag']}, MPF:{result['mpf_flag']}\n"
        report += f"    Text: {comment['text'][:100]}...\n"
        report += "-"*20 + "\n"
        
    return report
