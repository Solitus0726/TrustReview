import time
from openai import OpenAI
from .interfaces import Decomposer
from pydantic import BaseModel, Field
from typing import List

SYS_PROMPT='''Please analyze the following paragraph and extract all independent factual statements, categorized into two types: Event Facts and Descriptive Facts.

## Definitions:
- Event Facts:
Time-dependent facts that describe specific actions, changes, occurrences, or emotional/mental states. These involve entities doing something or experiencing something dynamically at a particular point in time, and can be situated along a timeline.
Examples:
The spacecraft entered Mars' orbit after a six-month journey.
Dr. Lin submitted her resignation.
Mary felt happy about her promotion.

- Descriptive Facts:
Time-independent facts that define, classify, or describe static attributes or relationships of entities. These do not occur at a specific time, and are considered stable or inherent properties.
Examples:
Helianthus is a genus in the daisy family Asteraceae.
Octopuses have three hearts.

## Instructions:
1. Break down the paragraph into individual, self-contained factual statements.
2. Resolve all pronouns and referring expressions to their full entity names for clarity.
3. Categorize each fact as either an Event Fact or a Descriptive Fact, according to the definitions above.
3. Output two separate lists:
- Event Facts List: List in chronological order.
- Descriptive Facts List: Order does not matter.'''

class EventTemp(BaseModel):
    Event: List[str] = Field(..., description="List of Event Facts.")
    Descriptive: List[str] = Field(..., description="List of Descriptive Facts.")

class DefaultDecomposer(Decomposer):
    def __init__(self, llm: str, client: OpenAI):
        self.llm = llm
        self.client = client

    def decompose(self, paragraph: str):
        
        prompt = SYS_PROMPT + f"\n\nParagraph: {paragraph}\n\nEvent Facts List and Descriptive Facts List:"
        tries = 0
        while True:
            try:
                resp = self.client.beta.chat.completions.parse(
                    model=self.llm,
                    messages=[{"role":"user","content":prompt}],
                    response_format=EventTemp,
                    temperature=0
                )
                events = [e.strip() for e in resp.choices[0].message.parsed.Event if e.strip()]
                descs  = [d.strip() for d in resp.choices[0].message.parsed.Descriptive if d.strip()]
                return events, descs
            except Exception:
                tries += 1
                if tries > 10:
                    return [], []
                time.sleep(1)