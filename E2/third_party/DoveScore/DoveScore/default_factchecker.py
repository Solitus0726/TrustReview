import time
from openai import OpenAI
from pydantic import BaseModel, Field
from .interfaces import FactChecker

class EventExist(BaseModel):
    Result: bool
    
class DefaultFactChecker(FactChecker):
    def __init__(self, llm: str, client: OpenAI):
        self.llm = llm
        self.client = client

    def check(self, paragraph: str, fact: str) -> bool:
        prompt = f"Context: {paragraph}\n\nFact: {fact} True or False?"
        tries = 0
        while True:
            try:
                resp = self.client.beta.chat.completions.parse(
                    model=self.llm,
                    messages=[
                        {"role":"system","content":"Check if the fact is true in the context. Return True or False."},
                        {"role":"user","content":prompt}
                    ],
                    response_format=EventExist,
                    temperature=0
                )
                return resp.choices[0].message.parsed.Result
            except Exception:
                tries += 1
                if tries > 10:
                    return False
                time.sleep(1)