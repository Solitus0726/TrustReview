from transformers import AutoModelForCausalLM, AutoTokenizer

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

class QwenEvaluator:
    def __init__(self, args):
        self.tokenizer = AutoTokenizer.from_pretrained(args.backbone)
        self.model = AutoModelForCausalLM.from_pretrained(
            args.backbone,
            torch_dtype="auto", 
            device_map="auto"
        )
       
    def evaluate(self, source, target):
        prompt = PROMPT_TEMPLATE.format(source=source, target=target)
        messages = [
            {"role": "user", "content": prompt}
        ]
        
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False 
        )
        model_inputs = self.tokenizer([text], return_tensors="pt").to(self.model.device)
       
        generated_ids = self.model.generate(
        **model_inputs,
        max_new_tokens=32768,
        do_sample=False,
        temperature=None, 
        top_p=None, 
        top_k=None, 
        )
        output_ids = generated_ids[0][len(model_inputs.input_ids[0]):].tolist() 

        content = self.tokenizer.decode(output_ids, skip_special_tokens=True).strip("\n")

        return content
