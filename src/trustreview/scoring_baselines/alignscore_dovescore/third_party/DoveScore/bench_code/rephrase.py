import os
from openai import OpenAI
from pydantic import BaseModel
import json
import time
from tqdm import tqdm
from typing import Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed

# API keys for alternating usage
api_key_1 = os.environ.get("OPENAI_API_KEY_1", "")
api_key_2 = os.environ.get("OPENAI_API_KEY_2", "")

# Initialize two clients
client_1 = OpenAI(api_key=api_key_1)
client_2 = OpenAI(api_key=api_key_2)

class Rephrase_Format(BaseModel):
    Original_Narrative_Technique: str
    Choosed_Narrative_Technique: str
    Rephrased: str

sys_prompt = """# Task: Rephrase

Rephrase a given paragraph by applying a different narrative sequencing technique. Follow the steps below carefully:

---

## Step 1: Identify the Original Narrative Technique

Read the original paragraph and determine which of the following sequencing techniques it uses:

- **Chronological Order**  
  Events are presented strictly in the order they occurred.

- **Flashback**  
  The paragraph begins with a later or climactic moment, then shifts back to earlier events.

- **Interjection**  
  The main narrative is interrupted by a relevant insert such as a memory, reflection, or side story.

- **Supplementary Narration**  
  Contextual background is added to support understanding, even if the details weren't part of the original sequence.

---

## Step 2: Rephrase Using a Different Technique

Choose a *different* narrative sequencing method from the list above and rephrase the paragraph accordingly.

**Guidelines for Rephrasing:**
- Use as much of the original wording as possible.
- Do **not** add any new events or fabricate details not present in the original.
- Avoid ambiguous expression.

---

Please output the result in the following format:

Original_Narrative_Technique: <original_narrative_technique>
Choosed_Narrative_Technique: <choosed_narrative_technique>
Rephrased: <rephrased_paragraph>
"""

def rephrase(paragraph, client):
    try_num=0
    while True:
        try:
            completion = client.beta.chat.completions.parse(
                model="gpt-4o-mini-2024-07-18",
                messages=[
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": paragraph},
                ],
                response_format=Rephrase_Format
            )
            o_n_t = completion.choices[0].message.parsed.Original_Narrative_Technique
            c_n_t = completion.choices[0].message.parsed.Choosed_Narrative_Technique
            rephrased = completion.choices[0].message.parsed.Rephrased
            if o_n_t.strip() == '' and c_n_t.strip() == '' and rephrased.strip() == '':
                raise Exception("Output is empty")
            break
        except:
            if try_num > 10:
                o_n_t = ''
                c_n_t = ''
                rephrased = ''
                break
            else:
                try_num += 1
                time.sleep(1)
    return {'o_n_t': o_n_t.strip(),  'c_n_t': c_n_t.strip(), 'rephrased': rephrased.strip()}

def process_item(item_with_index: Tuple[int, dict]) -> dict:
    """Process a single item with rephrasing"""
    index, item = item_with_index
    # Use different API key based on odd/even index
    client = client_1 if index % 2 == 0 else client_2
    
    # Rephrase target text
    rephrased_target_text = rephrase(item["target_text"], client)["rephrased"]
    item["rephrased_target_text"] = rephrased_target_text
    
    # Initialize rephrased_montage-lies dictionary if it doesn't exist
    if "rephrased_montage-lies" not in item:
        item["rephrased_montage-lies"] = {}
        
    for difficulty in ["easy", "medium", "hard", "extreme"]:
        if difficulty in item["montage-lies"]:
            rephrased_lie = rephrase(item["montage-lies"][difficulty], client)["rephrased"]
            item["rephrased_montage-lies"][difficulty] = rephrased_lie
    
    # Store the original index for sorting later
    item["original_index"] = index
    return item

if __name__ == "__main__":
    with open("data/montage_lies_quality_checked.json", "r") as f:
        data = json.load(f)
    
    # Concurrent execution
    max_workers = 10
    results = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        # Add index to select different API key based on odd/even
        futures = {executor.submit(process_item, (idx, item)): idx for idx, item in enumerate(data)}
        
        for future in tqdm(as_completed(futures), total=len(data), desc="Rephrasing paragraphs"):
            results.append(future.result())
    
    # Sort results by original index
    results.sort(key=lambda x: x.get("original_index", 0))

    with open("data/montage_lies_quality_checked_rephrased.json", "w") as f:
        json.dump(results, f, indent=4)
