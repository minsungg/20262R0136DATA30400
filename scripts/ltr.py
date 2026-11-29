"""Basic dense retrieval + learning-to-rank experiments.

Architectures: bi-encoder (CLS dot product), cross-encoder (joint CLS linear head),
and late interaction (token-level MaxSim). Training uses random negatives.
"""
import random, time
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel
from .config import DEVICE, BASE_MODEL_NAME
from .text_utils import get_item_text, get_query_text
from .evaluation import evaluate_recall
from .experiment.runner import ExperimentRun

ARCHITECTURES = ("biencoder", "crossencoder", "lateinteraction")
OBJECTIVES = ("pointwise", "pairwise", "listwise")

def _texts(catalog):
    return [get_item_text(x) for x in catalog]

class LTRModel(nn.Module):
    def __init__(self, architecture, model_name=BASE_MODEL_NAME, max_length=256):
        super().__init__()
        self.architecture=architecture; self.max_length=max_length
        self.tokenizer=AutoTokenizer.from_pretrained(model_name)
        self.encoder=AutoModel.from_pretrained(model_name)
        self.hidden=self.encoder.config.hidden_size
        self.head=nn.Linear(self.hidden,1) if architecture=="crossencoder" else None
    def _encode(self, texts):
        tok=self.tokenizer(texts,padding=True,truncation=True,max_length=self.max_length,return_tensors="pt")
        tok={k:v.to(DEVICE) for k,v in tok.items()}
        out=self.encoder(**tok)
        mask=tok["attention_mask"].unsqueeze(-1)
        # CLS representation for bi-encoder/cross-encoder; token representations for late interaction
        cls=out.last_hidden_state[:,0,:]
        return cls, out.last_hidden_state, tok["attention_mask"]
    def score_pairs(self, qtexts, itexts):
        if self.architecture=="crossencoder":
            toks=self.tokenizer(qtexts,itexts,padding=True,truncation=True,max_length=self.max_length,return_tensors="pt")
            toks={k:v.to(DEVICE) for k,v in toks.items()}
            cls=self.encoder(**toks).last_hidden_state[:,0,:]
            return self.head(cls).squeeze(-1)
        qcls,qt,qmask=self._encode(qtexts); icls,it,imask=self._encode(itexts)
        if self.architecture=="biencoder":
            return (nn.functional.normalize(qcls,dim=-1)*nn.functional.normalize(icls,dim=-1)).sum(-1)
        # Token-level MaxSim: mean over query tokens of maximum cosine similarity to item tokens.
        qtok=nn.functional.normalize(qt[:,1:,:],dim=-1); itok=nn.functional.normalize(it[:,1:,:],dim=-1)
        qm=qmask[:,1:]; im=imask[:,1:]
        sim=torch.einsum("bqh,bth->bqt",qtok,itok)
        sim=sim.masked_fill(im.unsqueeze(1)==0,-1e4).max(-1).values
        sim=sim.masked_fill(qm==0,0)
        return sim.sum(-1)/qm.sum(-1).clamp(min=1)
    def score_candidates(self, qtext, item_texts, batch_size=64):
        scores=[]
        for start in range(0,len(item_texts),batch_size):
            chunk=item_texts[start:start+batch_size]
            scores.extend(self.score_pairs([qtext]*len(chunk),chunk).detach().cpu().tolist())
        return scores

class _LTRDataset(Dataset):
    def __init__(self, examples): self.examples=examples
    def __len__(self): return len(self.examples)
    def __getitem__(self,i): return self.examples[i]

def _sample_examples(train_queries,catalog,negatives=4,seed=42):
    rng=random.Random(seed); lookup={x["item_id"]:get_item_text(x) for x in catalog}; ids=list(lookup)
    examples=[]
    for q in train_queries:
        pos=q["item_id"]
        if pos not in lookup: continue
        pool=[x for x in ids if x!=pos]
        negs=rng.sample(pool,min(negatives,len(pool)))
        examples.append((get_query_text(q),lookup[pos],[lookup[n] for n in negs]))
    return examples

def _objective_loss(scores,objective):
    # scores shape: batch x (positive followed by random negatives)
    if objective=="pointwise":
        labels=torch.zeros_like(scores); labels[:,0]=1
        return nn.functional.binary_cross_entropy_with_logits(scores,labels)
    if objective=="pairwise":
        return nn.functional.softplus(scores[:,1:]-scores[:,0:1]).mean()
    # Listwise cross-entropy over the candidate list, with positive at index zero.
    labels=torch.zeros(scores.shape[0],dtype=torch.long,device=scores.device)
    return nn.functional.cross_entropy(scores,labels)

def train_ltr(architecture,objective,train_queries,catalog,model_name=BASE_MODEL_NAME,
              negatives=4,epochs=1,batch_size=8,learning_rate=2e-5,max_length=256,seed=42):
    examples=_sample_examples(train_queries,catalog,negatives,seed)
    model=LTRModel(architecture,model_name,max_length).to(DEVICE)
    optimizer=torch.optim.AdamW(model.parameters(),lr=learning_rate)
    model.train()
    start=time.perf_counter()
    # Explicit batching keeps the basic training loop transparent and memory-aware.
    for epoch in range(epochs):
        random.Random(seed+epoch).shuffle(examples)
        for st in range(0,len(examples),batch_size):
            batch=examples[st:st+batch_size]
            qtexts=[]; itexts=[]; group=[]
            for q,pos,negs in batch:
                qtexts.extend([q]*(1+len(negs))); itexts.extend([pos]+negs)
                group.append(1+len(negs))
            scores=model.score_pairs(qtexts,itexts).view(len(batch),-1)
            loss=_objective_loss(scores,objective)
            optimizer.zero_grad(); loss.backward(); optimizer.step()
    return model,round(time.perf_counter()-start,3)

@torch.no_grad()
def evaluate_ltr(model,queries,catalog,catalog_ids,qrels,top_k=10,batch_size=64,query_limit=None):
    model.eval(); texts=_texts(catalog); ids=list(catalog_ids)
    eval_queries=list(queries[:query_limit]) if query_limit else list(queries)
    preds={}; score_dict={}; start=time.perf_counter()
    for q in eval_queries:
        scores=model.score_candidates(get_query_text(q),texts,batch_size=batch_size)
        ix=np.argsort(np.asarray(scores))[::-1][:top_k]
        qid=q["query_id"]; preds[qid]=[ids[i] for i in ix]; score_dict[qid]=[scores[i] for i in ix]
    elapsed=round(time.perf_counter()-start,3)
    metrics=evaluate_recall(preds,qrels,top_k,show_progress=False)
    metrics.update({"inference_time_sec":elapsed,"inference_time_per_query_sec":round(elapsed/max(1,len(eval_queries)),6),
                    "n_queries_scored":len(eval_queries)})
    return preds,score_dict,metrics

def run_ltr_experiment(architecture,objective,train_queries,catalog,catalog_ids,
                       validation_queries,qrels_val,top_k=10,negatives=4,epochs=1,
                       batch_size=8,learning_rate=2e-5,max_length=256,
                       validation_query_limit=None,experiment_root="experiments"):
    config={"experiment_id":"LTR","name":f"{architecture}_{objective}","architecture":architecture,
            "training_method":objective,"objective":objective,"negative_sampling":"random",
            "negative_count":negatives,"epochs":epochs,"batch_size":batch_size,
            "learning_rate":learning_rate,"max_length":max_length,
            "validation_query_limit":validation_query_limit,"candidate_scope":"full_catalog"}
    with ExperimentRun(config,experiment_root) as run:
        run.logger.info("Training %s/%s with random negatives",architecture,objective)
        model,train_time=train_ltr(architecture,objective,train_queries,catalog,negatives=negatives,
             epochs=epochs,batch_size=batch_size,learning_rate=learning_rate,max_length=max_length)
        run.logger.info("Training finished in %s sec; scoring catalog",train_time)
        preds,scores,metrics=evaluate_ltr(model,validation_queries,catalog,catalog_ids,qrels_val,
                   top_k=top_k,batch_size=batch_size*4,query_limit=validation_query_limit)
        metrics["training_time_sec"]=train_time; run.log_metrics(metrics); run.save_predictions(preds,scores)
    return preds,metrics,model

def run_ltr_grid(train_queries,catalog,catalog_ids,validation_queries,qrels_val,
                 architectures=ARCHITECTURES,objectives=OBJECTIVES,**kwargs):
    results={}
    for architecture in architectures:
        for objective in objectives:
            key=f"{architecture}_{objective}"
            results[key]=run_ltr_experiment(architecture,objective,train_queries,catalog,
                     catalog_ids,validation_queries,qrels_val,**kwargs)
    return results
