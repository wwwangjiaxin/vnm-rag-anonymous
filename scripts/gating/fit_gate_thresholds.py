#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import argparse ,json ,math ,re ,string 
from pathlib import Path 
from typing import Any ,Dict ,List 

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

def quantile (sorted_vals :List [float ],q :float )->float :
    if not sorted_vals :return 0.0 
    n =len (sorted_vals )
    if n ==1 :return sorted_vals [0 ]
    pos =q *(n -1 )
    lo =int (math .floor (pos ));hi =int (math .ceil (pos ))
    if lo ==hi :return sorted_vals [lo ]
    frac =pos -lo 
    return sorted_vals [lo ]*(1 -frac )+sorted_vals [hi ]*frac 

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

def build_thresholds (calib_samples :List [Dict [str ,Any ]],k :int ,tau :float ,q_good :float ,q_bad :float )->Dict [str ,Dict [str ,float ]]:
    feats_store ={"all":{},"templ":{},"non_templ":{}}
    for g in feats_store :
        for fn in ["margin","entropy","tail","overlap_mean","agreement"]:
            feats_store [g ][fn ]=[]

    for s in calib_samples :
        feats =compute_gate_features (s ,k =k ,tau =tau )
        g ="templ"if is_templated (s .get ("src_en",""))else "non_templ"
        for gg in ["all",g ]:
            for fn in ["margin","entropy","tail","overlap_mean","agreement"]:
                feats_store [gg ][fn ].append (float (feats [fn ]))

    def _make (g :str )->Dict [str ,float ]:
        out ={}
        for fn ,vals in feats_store [g ].items ():
            vs =sorted (vals )
            out [fn ]=quantile (vs ,q_bad )if fn =="entropy"else quantile (vs ,q_good )
        return out 

    th_all =_make ("all")
    thresholds ={"all":th_all ,"templ":th_all ,"non_templ":th_all }
    for g in ["templ","non_templ"]:
        if len (feats_store [g ]["margin"])>=200 :
            thresholds [g ]=_make (g )
    return thresholds 

def load_jsonl (p :str )->List [Dict [str ,Any ]]:
    out =[]
    with open (p ,"r",encoding ="utf-8")as f :
        for line in f :
            if line .strip ():
                out .append (json .loads (line ))
    return out 

ap =argparse .ArgumentParser ()
ap .add_argument ("--calib_jsonls",nargs ="+",required =True )
ap .add_argument ("--k",type =int ,default =4 )
ap .add_argument ("--tau",type =float ,default =0.02 )
ap .add_argument ("--q_good",type =float ,default =0.20 )
ap .add_argument ("--q_bad",type =float ,default =0.80 )
ap .add_argument ("--out_json",required =True )
args =ap .parse_args ()

calib =[]
for p in args .calib_jsonls :
    calib .extend (load_jsonl (p ))

th =build_thresholds (calib ,k =args .k ,tau =args .tau ,q_good =args .q_good ,q_bad =args .q_bad )
Path (args .out_json ).parent .mkdir (parents =True ,exist_ok =True )
Path (args .out_json ).write_text (json .dumps (th ,ensure_ascii =False ,indent =2 ),encoding ="utf-8")
print ("[DONE] wrote",args .out_json )
