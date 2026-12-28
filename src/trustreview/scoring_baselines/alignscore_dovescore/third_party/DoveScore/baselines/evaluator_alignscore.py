from alignscore import AlignScore

class AlignScoreEvaluator:
    def __init__(self, args):
        self.alignscorer = AlignScore(
            model='roberta-large',
            batch_size=64,
            device=args.device,
            ckpt_path='baselines/AlignScore-large.ckpt',
            evaluation_mode='nli_sp',
            verbose=False
        )

    def evaluate(self, source, target):
        score = self.alignscorer.score(contexts=[source], claims=[target])
        return score