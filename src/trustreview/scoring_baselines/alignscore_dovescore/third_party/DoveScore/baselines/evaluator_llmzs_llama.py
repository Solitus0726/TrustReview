from transformers import pipeline
import torch

PROMPT_TEMPLATE = '''You will be given a source text. You will then be given one target text to be evaluated.

Your task is to rate the information alignment of target text against the source text.

Please make sure you read and understand these instructions carefully. Please keep this source text open while reviewing, and refer to it as needed.


Evaluation Criteria:

Consistency (1-5) - the information alignment between the target text and the source text. A consistent target text contains only statements that are entailed by the source source text. Annotators were also asked to penalize target texts that contained hallucinated facts. 1 - worst, 5 - best.


Evaluation Steps:

1. Read the source text carefully and identify the main facts and details it presents.
2. Read the target text and compare it to the source text. Check if the target text contains any factual errors that are not supported by the source text.
4. Assign a score for consistency based on the Evaluation Criteria.

Note: only output the score for consistency, no other text.

Source Text: 

{source}

Target Text: 

{target}

Evaluation Form (scores ONLY):

- Consistency:'''

class LlamaEvaluator:
    def __init__(self, args):
        self.pipe = pipeline(
            "text-generation",
            model=args.backbone,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )
    
    def evaluate(self, source, target):
        prompt = PROMPT_TEMPLATE.format(source=source, target=target)
        messages = [
            {"role": "user", "content": prompt},
        ]
        outputs = self.pipe(
            messages,
            max_new_tokens=256,
            pad_token_id=self.pipe.tokenizer.eos_token_id,
            do_sample=False,
            top_p=None,
            temperature=None
        )
        output = outputs[0]["generated_text"][-1]['content']
        
        return output