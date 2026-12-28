from pydantic import BaseModel
from openai import OpenAI
import time
import re
import numpy as np
from nltk.tokenize import sent_tokenize


class Answer(BaseModel):
    answer: bool

class FactsList(BaseModel):
    facts: list[str]

class FactScoreEvaluator:
    def __init__(self, args):
        self.client = OpenAI(api_key=args.api_key)
        self.llm = args.backbone

    def detect_initials(self, text):
        pattern = r"[A-Z]\. ?[A-Z]\."
        match = re.findall(pattern, text)
        return [m for m in match]

    def fix_sentence_splitter(self, curr_sentences, initials):
        for initial in initials:
            if not np.any([initial in sent for sent in curr_sentences]):
                alpha1, alpha2 = [t.strip() for t in initial.split(".") if len(t.strip())>0]
                for i, (sent1, sent2) in enumerate(zip(curr_sentences, curr_sentences[1:])):
                    if sent1.endswith(alpha1 + ".") and sent2.startswith(alpha2 + "."):
                        # merge sentence i and i+1
                        curr_sentences = curr_sentences[:i] + [curr_sentences[i] + " " + curr_sentences[i+1]] + curr_sentences[i+2:]
                        break
        sentences = []
        combine_with_previous = None
        for sent_idx, sent in enumerate(curr_sentences):
            if len(sent.split())<=1 and sent_idx==0:
                assert not combine_with_previous
                combine_with_previous = True
                sentences.append(sent)
            elif len(sent.split())<=1:
                assert sent_idx > 0
                sentences[-1] += " " + sent
                combined_with_previous = False
            elif sent[0].isalpha() and not sent[0].isupper() and sent_idx > 0:
                assert sent_idx > 0, curr_sentences
                sentences[-1] += " " + sent
                combine_with_previous = False
            elif combine_with_previous:
                assert sent_idx > 0
                sentences[-1] += " " + sent
                combine_with_previous = False
            else:
                assert not combine_with_previous
                sentences.append(sent)
        return sentences

    def get_init_atomic_facts_from_sentence(self, sentences):
        prompts = []
        prompt_to_sent = {}
        atoms = {}
        for sentence in sentences:
            prompt =  "Please breakdown the following sentence into independent facts, return a list of facts: {}\n".format(sentence)
            prompts.append(prompt)
            prompt_to_sent[prompt] = sentence

        for prompt in prompts:
            try_num=0
            while True:
                try:
                    completion = self.client.beta.chat.completions.parse(
                        model=self.llm,
                        messages=[
                            {"role": "user", "content": prompt},
                        ],
                        response_format=FactsList,
                        temperature=0
                    )
                    ans = completion.choices[0].message.parsed.facts
                    ans = [f.strip() for f in ans if f.strip()!='']
                    if ans :
                        outputs = ans
                        break
                    else:
                        raise Exception("No facts found")
                except:
                    if try_num > 10:
                        outputs = []
                        print(f"Failed to get atomic facts for {sentence}")
                        break
                    else:
                        try_num += 1
                        time.sleep(1)
            atoms[prompt_to_sent[prompt]] = outputs

        return atoms

    def atomic_fact_generate(self, generation):
        paragraphs = [para.strip() for para in generation.split("\n") if len(para.strip()) > 0]

        sentences = []
        for para_idx, paragraph in enumerate(paragraphs):
            initials = self.detect_initials(paragraph)
            curr_sentences = sent_tokenize(paragraph)
            curr_sentences = self.fix_sentence_splitter(curr_sentences, initials)
            sentences += curr_sentences

        atoms = self.get_init_atomic_facts_from_sentence(sentences)
        atomic_facts_pairs = []
        for i, sent in enumerate(sentences):
            atomic_facts_pairs.append((sent, atoms[sent]))
        return atomic_facts_pairs

    def evaluate(self, source, target):
        atomic_facts = self.atomic_fact_generate(target)
        atomic_facts = list(set([fact.strip() for _, facts in atomic_facts for fact in facts if fact.strip() != '']))
        if len(atomic_facts)==0:
            return 0
        
        score_ans=[]
        for atom in atomic_facts:
            cur_prompt = "Answer the question based on the given context.\n\nText: {}\n\nInput: {} True or False?\nOutput:".format(source, atom)
            try_num=0
            while True:
                try:
                    completion = self.client.beta.chat.completions.parse(
                        model=self.llm,
                        messages=[
                            {"role": "user", "content": cur_prompt},
                        ],
                        response_format=Answer,
                        temperature=0
                    )
                    ans = completion.choices[0].message.parsed.answer
                    if ans is not None:
                        score_ans.append(1) if ans else score_ans.append(0)
                        break
                    else:
                        raise Exception("Answer is None")
                except:
                    if try_num > 10:
                        score_ans.append(0)
                        print(f"Failed to get a valid score for {source} and {target}")
                        break
                    else:
                        try_num += 1
                        time.sleep(1)

        return float(np.mean(score_ans))
