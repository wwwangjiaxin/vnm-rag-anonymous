#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import argparse ,json ,math ,re ,string 
from pathlib import Path 
from typing import Any ,Dict ,List ,Tuple 

STOPWORDS_GATE ={
"a","an","the","this","that","these","those","is","are","was","were","be","been",
"of","to","in","on","at","for","with","and","or","as","by","from","it","its",
"there","here","his","her","their","my","your","our","but","into","over","under",
"near","after","before","during","while"
}
_TEMPL_PATTERNS =[r"^this is (a|an)\b",r"^there is (a|an)\b"]

def _tok_gate (s :str )->List [str ]:
    s =(s or "").lower ().translate (str .maketrans ("","",string .punctuation ))
    return [t for t in s .split ()if t and t not in STOPWORDS_GATE ]

def is_templated (x :str )->bool :
    x0 =(x or "").strip ().lower ()
    for p in _TEMPL_PATTERNS :
        if re .match (p ,x0 ):
            return True 
    return len (_tok_gate (x0 ))<=5 

def jaccard (a :set ,b :set )->float :
    if not a and not b :return 1.0 
    if not a or not b :return 0.0 
    return len (a &b )/max (1 ,len (a |b ))

def overlap_ratio (q :set ,n :set )->float :
    if not q :return 0.0 
    return len (q &n )/max (1 ,len (q ))

def softmax (xs :List [float ],tau :float =0.02 )->List [float ]:
    if not xs :return []
    m =max (xs )
    exps =[math .exp ((x -m )/max (1e-8 ,tau ))for x in xs ]
    s =sum (exps )
    return [e /s for e in exps ]if s >0 else [1.0 /len (xs )]*len (xs )

def norm_entropy (probs :List [float ])->float :
    if not probs :return 1.0 
    k =len (probs )
    H =0.0 
    for p in probs :
        if p >0 :H -=p *math .log (p )
    return H /max (1e-8 ,math .log (max (2 ,k )))

def compute_gate_features (sample :Dict [str ,Any ],k :int ,tau :float )->Dict [str ,float ]:
    retrieved =sample .get ("retrieved",[])or []
    if len (retrieved )<k :
        return {"has_k":0.0 ,"margin":0.0 ,"entropy":1.0 ,"tail":0.0 ,"overlap_mean":0.0 ,"agreement":0.0 }

    topk =retrieved [:k ]
    scores =[float (x .get ("score",0.0 ))for x in topk ]
    scores_sorted =sorted (scores ,reverse =True )
    s1 =scores_sorted [0 ]
    s2 =scores_sorted [1 ]if len (scores_sorted )>1 else scores_sorted [0 ]
    sk =scores_sorted [-1 ]

    probs =softmax (scores_sorted ,tau =tau )
    ent =norm_entropy (probs )

    q_tok =set (_tok_gate (sample .get ("src_en","")))

    overlaps =[]
    nbr_sets =[]
    for x in topk :
        t =x .get ("en_text","")or ""
        nt =set (_tok_gate (t ))
        nbr_sets .append (nt )
        overlaps .append (overlap_ratio (q_tok ,nt ))
    overlap_mean =sum (overlaps )/max (1 ,len (overlaps ))

    if len (nbr_sets )<=1 :
        agreement =1.0 
    else :
        s =0.0 
        c =0 
        for i in range (len (nbr_sets )):
            for j in range (i +1 ,len (nbr_sets )):
                s +=jaccard (nbr_sets [i ],nbr_sets [j ])
                c +=1 
        agreement =s /max (1 ,c )

    return {"has_k":1.0 ,"margin":s1 -s2 ,"entropy":ent ,"tail":sk ,"overlap_mean":overlap_mean ,"agreement":agreement }

def gate_decide (feats :Dict [str ,float ],th :Dict [str ,float ])->Tuple [bool ,str ]:
    if feats .get ("has_k",0.0 )<0.5 :
        return False ,"few_neighbors"
    if feats ["entropy"]>th ["entropy"]:
        return False ,"high_entropy"
    if feats ["margin"]<th ["margin"]:
        return False ,"low_margin"
    if feats ["tail"]<th ["tail"]:
        return False ,"low_tail"
    if feats ["overlap_mean"]<th ["overlap_mean"]:
        return False ,"low_overlap"
    if feats ["agreement"]<th ["agreement"]:
        return False ,"low_agreement"
    return True ,"ok"

def load_jsonl (p :str )->List [Dict [str ,Any ]]:
    out =[]
    with open (p ,"r",encoding ="utf-8")as f :
        for line in f :
            if line .strip ():
                out .append (json .loads (line ))
    return out 

ap =argparse .ArgumentParser ()
ap .add_argument ("--in_kw_strong_jsonl",required =True )
ap .add_argument ("--thresholds_json",required =True )
ap .add_argument ("--k",type =int ,default =4 )
ap .add_argument ("--tau",type =float ,default =0.02 )
ap .add_argument ("--out_log_jsonl",required =True )
args =ap .parse_args ()

th_all =json .loads (Path (args .thresholds_json ).read_text (encoding ="utf-8"))
samples =load_jsonl (args .in_kw_strong_jsonl )

Path (args .out_log_jsonl ).parent .mkdir (parents =True ,exist_ok =True )
with open (args .out_log_jsonl ,"w",encoding ="utf-8")as w :
    for s in samples :
        feats =compute_gate_features (s ,k =args .k ,tau =args .tau )
        group ="templ"if is_templated (s .get ("src_en",""))else "non_templ"
        th =th_all .get (group ,th_all ["all"])
        gate_on ,reason =gate_decide (feats ,th )
        w .write (json .dumps ({
        "gate_on":gate_on ,
        "gate_reason":reason ,
        "features":feats ,
        "thresholds":th ,
        "group":group 
        },ensure_ascii =False )+"\n")

print ("[DONE] wrote",args .out_log_jsonl )
