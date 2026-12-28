import time
from openai import OpenAI
from pydantic import BaseModel, Field
from .interfaces import Sorter

SYS_PROMPT = """You are a helpful assistant that determines the correct chronological order of events in a paragraph.
Do NOT add, remove, or change any events. Only reorder the exact events from the input list. """

FEW_SHOT_EXAMPLE = """
Example 1:
Paragraph:
\"\"\"
Tom woke up early. He brushed his teeth and then had breakfast. After that, he went for a run.
\"\"\"
Events:
- Tom had breakfast
- Tom woke up
- Tom went for a run
- Tom brushed his teeth

Ordered Events:
[Tom woke up, Tom brushed his teeth, Tom had breakfast, Tom went for a run]

---

Example 2:
Paragraph:
\"\"\"
After she went out for lunch, Sarah called her friend. Earlier in the morning, she had replied to a message right after checking her email.
\"\"\"

Events:
- Sarah checked her email  
- Sarah went out for lunch  
- Sarah called her friend  
- Sarah replied to a message  

Ordered Events:
[Sarah checked her email, Sarah replied to a message, Sarah went out for lunch, Sarah called her friend]    

---


Now sort the following events based on the paragraph below, and return as a list of events:
"""

class OrderedEvents(BaseModel):
    Events: list[str]

class DefaultSorter(Sorter):
    def __init__(self, llm: str, client: OpenAI):
        self.llm = llm
        self.client = client

    def sort(self, paragraph: str, events: list[str]) -> list[str]:
        
        formatted = "\n".join(f"- {e}" for e in events)
        prompt = f"{FEW_SHOT_EXAMPLE}\nParagraph:\n\"\"\"{paragraph}\"\"\"\n\nEvents:\n{formatted}\n\nOrdered Events:"
        tries = 0
        while True:
            try:
                resp = self.client.beta.chat.completions.parse(
                    model=self.llm,
                    messages=[
                        {"role":"system","content":SYS_PROMPT},
                        {"role":"user","content":prompt}
                    ],
                    response_format=OrderedEvents,
                    temperature=0
                )
                ordered = resp.choices[0].message.parsed.Events
                if sorted(ordered) == sorted(events):
                    return ordered
                raise ValueError("Mismatch")
            except Exception:
                tries += 1
                if tries > 10:
                    return events
                time.sleep(1)