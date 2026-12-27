"""Inspect unconstrained answer prefixes without changing the prompt or token rules."""
from collections import Counter
import json
from pathlib import Path

import torch

from qwen_eval import parser, questions, select
from qwen_language import Qwen, read_rgb
from visa_experts import load_pilot


@torch.no_grad()
def run(args):
    torch.set_num_threads(args.threads)
    groups = load_pilot(args.index)
    ann = json.loads(args.mmad.read_text(encoding="utf-8")) if args.mmad else {}
    net = Qwen(args.model,args.device,args.pixels)
    records = []
    counts = Counter()
    args.output.mkdir(parents=True,exist_ok=False)
    with (args.output/"prefixes.jsonl").open("x",encoding="utf-8") as stream:
        for p,rows in sorted(groups.items()):
            if args.products and p not in args.products:
                continue
            ref = read_rgb(args.images/rows[0]["reference"])
            for i in select(rows,args.per_label):
                r = rows[i]
                image = read_rgb(args.images/r["image"])
                for shots in args.shots:
                    for task,qi,prompt,options,answer,pair in questions(r,shots,args.tasks,ann):
                        batch = net.inputs([image,ref] if shots else [image],prompt)
                        result = net.model.generate(**batch,do_sample=False,num_beams=1,use_cache=True,
                                                    max_new_tokens=args.limit,return_dict_in_generate=True,
                                                    output_scores=True)
                        generated = result.sequences[0,batch.input_ids.size(1):].tolist()
                        logits = result.scores[0][0].float()
                        token = net.proc.tokenizer.decode([generated[0]],skip_special_tokens=False)
                        text = net.proc.tokenizer.decode(generated,skip_special_tokens=False)
                        values = {k:float(logits[net.letters[k]]) for k in options}
                        prefix = dict(id=r["id"],product=p,shots=shots,task=task,qi=qi,
                                      first=token,first_id=generated[0],first_valid=token in list(options),
                                      prefix=text,token_count=len(generated),target=answer,logits=values)
                        records.append(prefix)
                        counts[(shots,task,token)] += 1
                        stream.write(json.dumps(prefix,ensure_ascii=False,allow_nan=False)+"\n")
                        stream.flush()
                print("Generated",len(records),"prefixes",flush=True)
    report = dict(records=len(records),max_new_tokens=args.limit,
                  first_tokens=[dict(shots=s,task=k,token=t,n=n) for (s,k,t),n in counts.most_common()])
    (args.output/"summary.json").write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding="utf-8")
    print(report,flush=True)


if __name__=="__main__":
    p = parser()
    p.description = __doc__
    p.set_defaults(per_label=1,shots=[1])
    p.add_argument("--limit",type=int,default=16)
    opt = p.parse_args()
    if not 1<=opt.limit<=80:
        p.error("Choose a bounded diagnostic length")
    run(opt)
