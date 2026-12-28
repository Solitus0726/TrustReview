from pydantic import BaseModel
from openai import OpenAI
import time

PROMPT_TEMPLATE ='''You will be given a source text. You will then be given one target text to be evaluated.

Your task is to rate the information alignment of target text against the source text.

Please make sure you read and understand these instructions carefully. Please keep this source text open while reviewing, and refer to it as needed.


Evaluation Criteria:

Consistency (1-5) - the information alignment between the target text and the source text. A consistent target text contains only statements that are entailed by the source source text. Annotators were also asked to penalize target texts that contained hallucinated facts. 1 - worst, 5 - best.


Evaluation Steps:

1. Read the source text carefully and identify the main facts and details it presents.
2. Read the target text and compare it to the source text. Check if the target text contains any factual errors that are not supported by the source text.
3. Assign a score for consistency based on the Evaluation Criteria.


Source Text: 

{source}

Target Text: 

{target}


Evaluation Form (scores ONLY):

- Consistency:'''

class EvaluationForm(BaseModel):
    consistency: int

class OpenAIEvaluator:
    def __init__(self, args):
        self.client = OpenAI(api_key=args.api_key)
        self.llm = args.backbone

    def evaluate(self, source, target):
        prompt = PROMPT_TEMPLATE.format(source=source, target=target)

        try_num = 0
        while True:
            try:
                completion = self.client.beta.chat.completions.parse(
                    model=self.llm,
                    messages=[
                        {"role": "user", "content": prompt},
                    ],
                    response_format=EvaluationForm,
                    temperature=0
                )
                ans = completion.choices[0].message.parsed.consistency
                if ans in [1,2,3,4,5]:
                    score = (ans-1)/4
                    break
                else:
                    raise Exception("Score is not in [1,2,3,4,5]")
            except:
                if try_num > 10:
                    score = 0
                    print(f"Failed to get a valid score for {source} and {target}")
                    break
                else:
                    try_num += 1
                    time.sleep(1)
        
        return score