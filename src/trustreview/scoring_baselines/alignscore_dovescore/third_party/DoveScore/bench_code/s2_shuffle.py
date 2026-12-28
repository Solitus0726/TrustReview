from typing import List, Dict
import random
from math import comb
import json
from tqdm import tqdm

def random_list_with_n_inversions(n, m=None):
    inv_vec = [m-1-i for i in range(m)]
    diff = sum(inv_vec) - n
    while diff > 0:
        i = random.randrange(0, m)
        if inv_vec[i] > 0:
            inv_vec[i] -= 1
            diff -= 1
    avail = list(range(1, m+1))
    perm = []
    for c in inv_vec:
        perm.append(avail.pop(c))
    return perm
    
def count_inversions(arr: List[str], order_map: Dict[str, int]) -> int:
    """Count the number of inversions in a list relative to the original event order given by order_map."""
    n = len(arr)
    inversions = 0
    for i in range(n):
        for j in range(i+1, n):
            if order_map[arr[i]] > order_map[arr[j]]:
                inversions += 1
    return inversions

def max_inversions(n: int) -> int:
    """Calculate maximum possible inversions for a list of length n."""
    return comb(n, 2)  # n*(n-1)//2


def get_shuffled_under_control(events: List[str], idx: int) -> dict:
    """Get different difficulty levels based on inversion count ranges relative to the original event order."""
    n = len(events)
    max_inv = max_inversions(n)
    order_map = {event: idx for idx, event in enumerate(events)}
    
    ranges = {
        "easy": (int(0.80 * max_inv), int(0.90 * max_inv)),
        "medium": (int(0.55 * max_inv), int(0.65 * max_inv)),
        "hard": (int(0.30 * max_inv), int(0.40 * max_inv)),
        "extreme": (int(0.05 * max_inv), int(0.15 * max_inv))
    }
    
    result = {}
    
    # Generate shuffled lists with specific inversion counts
    for difficulty, (min_inv, max_inv_range) in ranges.items():
        # Choose a target inversion count within the range
        target_inv = random.randint(min_inv, max_inv_range)
        
        # Generate indices with the target number of inversions
        indices = random_list_with_n_inversions(target_inv, n)
        
        # Map the indices to the actual events
        shuffled = [events[i-1] for i in indices]  # -1 because indices are 1-based
        
        # Calculate actual inversions to verify
        actual_inversions = count_inversions(shuffled, order_map)
        
        # Check if target inversions match actual inversions
        inversion_check = 1 if target_inv != actual_inversions else 0
        
        result[difficulty] = {
            "events": shuffled,
            "min_inversions": min_inv,
            "max_inversions": max_inv_range,
            "target_inversions": target_inv,
            "actual_inversions": actual_inversions,
            "inversion_check": inversion_check
        }
    
    return result

def main():
    with open("bench/decomposed.json", "r") as f:
        data = json.load(f)
    # only keep the items with the key of events
    data = [item for item in data if item["is_narrative"] and len(item["events"]) > 1]

    for idx, item in enumerate(tqdm(data, desc="shuffle")):
        events = item["events"]
        shuffled_result = get_shuffled_under_control(events, idx)
    
        data[idx]["shuffled_events"] = shuffled_result
            
           
    with open("bench/shuffled.json", "w") as f:
        json.dump(data, f, indent=4)

if __name__ == "__main__":
    main()