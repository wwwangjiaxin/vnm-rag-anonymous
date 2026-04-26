#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Reliability-aware final selection with COMET-QE.
The gate decides whether the conservative text-retrieval fallback is restored;
COMET-QE then selects among the surviving candidates.
"""
import argparse ,json ,os 
from pathlib import Path 
from typing import List 
import torch 

os .environ .setdefault ('HF_HUB_OFFLINE','1')
os .environ .setdefault ('TRANSFORMERS_OFFLINE','1')
os .environ .setdefault ('HF_DATASETS_OFFLINE','1')
os .environ .setdefault ('TOKENIZERS_PARALLELISM','false')

def read_lines (p :str )->List [str ]:
    with open (p ,'r',encoding ='utf-8')as f :
        return [x .rstrip ('\n')for x in f ]

def write_lines (p :str ,rows :List [str ]):
    Path (p ).parent .mkdir (parents =True ,exist_ok =True )
    with open (p ,'w',encoding ='utf-8')as f :
        for x in rows :
            f .write (x +'\n')

def src_from_jsonl (p :str )->List [str ]:
    out =[]
    with open (p ,'r',encoding ='utf-8')as f :
        for line in f :
            if not line .strip ():continue 
            obj =json .loads (line )
            out .append (str (obj .get ('src_en',obj .get ('en',obj .get ('source',obj .get ('source_en',''))))))
    return out 

def load_qe (ckpt :str ):
    try :
        from comet import load_from_checkpoint 
    except Exception :
        from comet .models import load_from_checkpoint 
    m =load_from_checkpoint (ckpt )
    m .eval ()
    return m 

def predict (m ,samples ,bs :int ,use_gpu :bool ):
    if use_gpu and torch .cuda .is_available ():
        try :return m .predict (samples ,batch_size =bs ,gpus =1 )
        except TypeError :return m .predict (samples ,batch_size =bs ,accelerator ='gpu',devices =1 )
    try :return m .predict (samples ,batch_size =bs ,gpus =0 )
    except TypeError :return m .predict (samples ,batch_size =bs ,accelerator ='cpu',devices =1 )

def scores (pred ):
    if hasattr (pred ,'scores'):return [float (x )for x in list (pred .scores )]
    if isinstance (pred ,dict )and 'scores'in pred :return [float (x )for x in pred ['scores']]
    if isinstance (pred ,(tuple ,list ))and pred and isinstance (pred [0 ],list ):return [float (x )for x in pred [0 ]]
    raise RuntimeError (f'Unknown COMET output type: {type (pred )}')

def score (m ,srcs ,mts ,bs ,use_gpu ):
    return scores (predict (m ,[{'src':s ,'mt':t }for s ,t in zip (srcs ,mts )],bs ,use_gpu ))

def main ():
    ap =argparse .ArgumentParser ()
    ap .add_argument ('--dataset',default ='vg')
    ap .add_argument ('--data_root',required =True )
    ap .add_argument ('--lang',required =True )
    ap .add_argument ('--split',required =True )
    ap .add_argument ('--src_jsonl',required =True )
    ap .add_argument ('--gate_log_jsonl',required =True )
    ap .add_argument ('--sys_strong_fusion',required =True )
    ap .add_argument ('--sys_both_kw',required =True )
    ap .add_argument ('--sys_text_only',required =True )
    ap .add_argument ('--qe_ckpt',required =True )
    ap .add_argument ('--bs',type =int ,default =32 )
    ap .add_argument ('--use_gpu',action ='store_true')
    ap .add_argument ('--eps',type =float ,default =0.0 )
    ap .add_argument ('--out_sys',required =True )
    ap .add_argument ('--out_detail',required =True )
    args =ap .parse_args ()

    srcs =src_from_jsonl (args .src_jsonl )
    gate_on =[bool (json .loads (x ).get ('gate_on',False ))for x in read_lines (args .gate_log_jsonl )if x .strip ()]
    fusion =read_lines (args .sys_strong_fusion )
    both =read_lines (args .sys_both_kw )
    text =read_lines (args .sys_text_only )
    n =min (len (srcs ),len (gate_on ),len (fusion ),len (both ),len (text ))
    srcs =srcs [:n ];gate_on =gate_on [:n ];fusion =fusion [:n ];both =both [:n ];text =text [:n ]

    qe =load_qe (args .qe_ckpt )
    if args .use_gpu and torch .cuda .is_available ():qe .to ('cuda')
    sf =score (qe ,srcs ,fusion ,args .bs ,args .use_gpu )
    sb =score (qe ,srcs ,both ,args .bs ,args .use_gpu )
    off =[i for i ,g in enumerate (gate_on )if not g ]
    st_off =score (qe ,[srcs [i ]for i in off ],[text [i ]for i in off ],args .bs ,args .use_gpu )if off else []
    off_map ={idx :j for j ,idx in enumerate (off )}

    out =[];counts ={'fusion':0 ,'both':0 ,'text_fallback':0 }
    Path (args .out_detail ).parent .mkdir (parents =True ,exist_ok =True )
    with open (args .out_detail ,'w',encoding ='utf-8')as f :
        for i in range (n ):
            name ='fusion';best =sf [i ];best_text =fusion [i ]
            if sb [i ]>best +args .eps :
                name ='both';best =sb [i ];best_text =both [i ]
            if i in off_map and st_off [off_map [i ]]>best +args .eps :
                name ='text_fallback';best =st_off [off_map [i ]];best_text =text [i ]
            counts [name ]+=1 ;out .append (best_text )
            rec ={'idx':i ,'gate_on':gate_on [i ],'picked':name ,'qe_fusion':sf [i ],'qe_both':sb [i ]}
            if i in off_map :rec ['qe_text_fallback']=st_off [off_map [i ]]
            f .write (json .dumps (rec ,ensure_ascii =False )+'\n')
    write_lines (args .out_sys ,out )
    print (json .dumps ({'output':args .out_sys ,'n':n ,'counts':counts },ensure_ascii =False ))
if __name__ =='__main__':main ()
