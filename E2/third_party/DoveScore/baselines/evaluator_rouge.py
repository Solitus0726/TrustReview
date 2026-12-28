from rouge import Rouge

class RougeEvaluator:
    def __init__(self,args):
        self.rouge = Rouge()
        self.rouge_type = args.backbone
  
        
    def evaluate(self, source, target):
        try:
            score = self.rouge.get_scores(refs=source, hyps=target)[0][self.rouge_type]['p']
        except:
            score = 0
            
        return score
