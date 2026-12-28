from openai import OpenAI
from pydantic import BaseModel
import json
from tqdm import tqdm
import time

api_key = OPENAI_API_KEY
client = OpenAI(api_key=api_key)

DECOMPOSE_STORY_PROMPT = """Break down the following paragraph into a list of independent events, listed in chronological order. Resolve all pronouns and referring expressions to their corresponding specific entities. Output only the event list and nothing else.

{paragraph}
"""

CHECK_NARRATIVE_PROMPT = """Check if the following paragraph is a narrative. If it is, return True. If it is not, return False.

{paragraph}
"""

class Events(BaseModel):
    events: list[str]

class CheckResult(BaseModel):
    result: bool

def decompose_story(paragraph: str) -> list[str]:
    prompt = f"""{DECOMPOSE_STORY_PROMPT.format(paragraph=paragraph)}"""
    try_num=0
    while True:
        try:
            response = client.beta.chat.completions.parse(
            model="gpt-4o-mini-2024-07-18",
            messages=[
                {"role": "user", "content": prompt}
                ],
                response_format=Events
            )
            events = response.choices[0].message.parsed.events
            if events is not None:
                break
            else:
                raise Exception("No events found")
        except:
            if try_num > 10:
                events=[]
                break
            else:
                try_num += 1
                time.sleep(1)
    return events

def check_narrative(paragraph: str) -> bool:
    prompt = f"""{CHECK_NARRATIVE_PROMPT.format( paragraph=paragraph)}"""
    try_num=0
    while True:
        try:
            response = client.beta.chat.completions.parse(
            model="gpt-4o-mini-2024-07-18",
            messages=[
                {"role": "user", "content": prompt}
                ],
                response_format=CheckResult
            )
            result = response.choices[0].message.parsed.result
            if result is not None:
                break
            else:
                raise Exception("No result found")
        except:
            if try_num > 10:
                result=False
                break
            else:
                try_num += 1
                time.sleep(1)
    return result

def main():

    output_path = "bench/decomposed.json"
    
    with open("bench/sampled_data.json", "r") as f:
        data = json.load(f)
        
    new_data = []
    for item in tqdm(data, desc="Decomposing"):
        target = item["target_text"]
        item["events"] = decompose_story(target)
        item["is_narrative"] = check_narrative(target)
        new_data.append(item)
    # Save final results
    with open(output_path, "w") as f:
        json.dump(new_data, f, indent=4)

if __name__ == "__main__":
    main()
