# Long-Form Information Alignment Evaluation Beyond Atomic Facts

**DoveScore** (**D**escriptive and **O**rdered-Event **Ve**rification **Score**) is a fine-grained information alignment evaluation framework introduced in our paper:  
**[Long-Form Information Alignment Evaluation Beyond Atomic Facts]()**


Existing fine-grained evaluation frameworks such as **AlignScore** and **FactScore** typically decompose the target text into atomic facts, verify each against retrieved evidence, and then aggregate the verification results into an overall judgment. While effective for surface-level factuality, this approach suffers from a critical blind spot:

> **It overlooks relationships and dependencies between facts.**  
> Even when all individual statements are accurate, reordering them can reverse implied causal chains and mislead readers.

---

## Our Benchmark: MontageLie

We introduce **MontageLie**, a novel benchmark designed to test the limitations of current information alignment evaluators. Inspired by the cinematic concept of [montage](https://en.wikipedia.org/wiki/Montage_(filmmaking))—which constructs new meaning by sequencing real scenes—**MontageLie** generates "montage-style lies": deceptive texts composed entirely of truthful statements, deliberately reordered to imply misleading narratives. These manipulations do not fabricate any facts, but instead distort causal relationships by altering event order.

To evaluate model robustness systematically, the benchmark includes **four difficulty levels**, each representing increasing subtlety in causal distortion.

To download the MontageLie benchmark:
```python
from datasets import load_dataset
dataset = load_dataset("Dannalily/MontageLie")
```
---
## Our Solution: DoveScore

To address this limitation, we propose **DoveScore**, a framework that explicitly incorporates both:
- **Atomic factual accuracy**, and
- **Event order consistency**

DoveScore is a **modular** and **customizable** evaluation pipeline composed of three main components:

1. **Decomposer**: Extracts fine-grained descriptive and event-level facts from the target text.
2. **FactChecker**: Verifies the factual accuracy of each extracted fact using a reference source (e.g., retrieved evidence or provided context).
3. **Sorter**: Orders verified event facts based on both source and target text to compute temporal alignment.

Our default implementation uses OpenAI language models for each component, but you can plug in your own modules as needed.


## Installation

To install DoveScore:

```bash
git clone https://github.com/dannalily/DoveScore.git
cd DoveScore
pip install .
```

## Use Case 1: Using DoveScore with Default Modules
```python
import argparse
from DoveScore import DoveScoreEvaluator

def main():

    parser = argparse.ArgumentParser(description="Use DoveScoreEvaluator to score a sample.")
    parser.add_argument("--api_key", required=True, help="Your OpenAI API key")
    parser.add_argument("--backbone", default="gpt-4o-mini", help="LLM model name")
    args = parser.parse_args()

    evaluator = DoveScoreEvaluator(args)

    source_text = (
        "Alice woke up early. "
        "She brushed her teeth. Then, she had breakfast. "
        "After that, she went for a run."
    )
    target_text = (
        "Alice woke up early. "
        "She had breakfast. Then, she brushed her teeth. "
        "Then she went for a run."
    )
    result = evaluator.evaluate(source_text, target_text)

   
    print("Total score:         ", result["total_score"])
    print("Event accuracy:      ", result["event_score"])
    print("Order consistency:   ", result["order_score"])
    print("Descriptive accuracy:", result["descriptive_score"])
    print("Extracted events:    ", result["events"])
    print("Extracted descriptives:", result["descriptives"])

if __name__ == "__main__":
    main()
```
Example Output: 
```
Total score:          0.8666666666666667  
Event accuracy:       1.0  
Order consistency:    0.8333333333333334  
Descriptive accuracy: 1.0  
Extracted events:     ['Alice woke up early.', 'Alice had breakfast.', 'Alice brushed her teeth.', 'Alice went for a run.']  
Extracted descriptives: ['Alice is a person.']  
```
## Use Case 2: Using DoveScore with Custom Modules
```python
import argparse
from typing import List, Tuple
from DoveScore import DoveScoreEvaluator
from dove_score_evaluator.interfaces import Decomposer

class YourDecomposer(Decomposer):
    def decompose(self, paragraph: str) -> Tuple[List[str], List[str]]:
        # Your decomposition logic here
        ...
        return events, descriptives

def main():
    parser = argparse.ArgumentParser(description="Use DoveScoreEvaluator with a custom Decomposer.")
    parser.add_argument("--api_key", required=True, help="Your OpenAI API key (required for default modules)")
    parser.add_argument("--backbone", default="gpt-4o-mini", help="LLM model name")
    args = parser.parse_args()

    # Inject your custom module into args
    args.decomposer = YourDecomposer()

    evaluator = DoveScoreEvaluator(args)

    source_text = (
        "Alice woke up early. "
        "She brushed her teeth. Then, she had breakfast. "
        "After that, she went for a run."
    )
    target_text = (
        "Alice woke up early. "
        "She had breakfast. Then, she brushed her teeth. "
        "Then she went for a run."
    )

    result = evaluator.evaluate(source_text, target_text)

    print("Total score:         ", result["total_score"])
    print("Event accuracy:      ", result["event_score"])
    print("Order consistency:   ", result["order_score"])
    print("Descriptive accuracy:", result["descriptive_score"])
    print("Extracted events:    ", result["events"])
    print("Extracted descriptives:", result["descriptives"])

if __name__ == "__main__":
    main()
```

> Note: To override default modules (like Decomposer, FactChecker, or Sorter), simply attach them as attributes to args before instantiating DoveScoreEvaluator, e.g.:
```python
args.factchecker = YourFactChecker()
args.sorter = YourSorter()
```

## Citation
If you find the metric and this repo helpful, please consider cite:
```
@article{zheng2025long,
  title={Long-Form Information Alignment Evaluation Beyond Atomic Facts},
  author={Zheng, Danna and Lapata, Mirella and Pan, Jeff Z},
  journal={arXiv preprint arXiv:2505.15792},
  year={2025}
}
```

