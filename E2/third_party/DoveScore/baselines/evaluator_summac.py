import sys
sys.path.append("baselines/src/summac")
from summac.model_summac import SummaCZS, SummaCConv

class SummacEvaluator:
    def __init__(self,args):
        if args.backbone == 'summac_conv':
            self.model = SummaCConv(models=["vitc"], bins='percentile', granularity="sentence", 
                                    nli_labels="e", device=args.device, start_file="default", agg="mean")
        elif args.backbone == 'summac_zs':
            self.model = SummaCZS(granularity="sentence", model_name="vitc", device=args.device)
        else:
            raise ValueError(f"Invalid model type: {args.model_type}")

    def evaluate(self, source, target):
    
        score = self.model.score([source], [target])['scores'][0]
        
        return score