#!/usr/bin/env python
# -*- coding: utf-8 -*-

'VNM-RAG utility script.'

import os 
import sys 
import json 
import argparse 
import warnings 
import logging 
from pathlib import Path 
from typing import List ,Dict ,Tuple ,Optional 

import pandas as pd 
import torch 
import sacrebleu 

# Implementation note.
os .environ .setdefault ("HF_HUB_OFFLINE","1")
os .environ .setdefault ("TRANSFORMERS_OFFLINE","1")
os .environ .setdefault ("TOKENIZERS_PARALLELISM","false")

warnings .filterwarnings ("ignore",category =UserWarning )
logging .getLogger ("pytorch_lightning").setLevel (logging .ERROR )
logging .getLogger ("lightning.pytorch").setLevel (logging .ERROR )
logging .getLogger ("lightning").setLevel (logging .ERROR )

# ====== COMET / XCOMET ======
try :
    from comet .models .regression .regression_metric import RegressionMetric 
except Exception :
    RegressionMetric =None 

try :
    from comet .models .multitask .xcomet_metric import XCOMETMetric 
except Exception :
    XCOMETMetric =None 


LANG_NAME ={
"ha":"Hausa",
"kr":"Kanuri",
"ti":"Tigrinya",
}

LANG_PATHS ={
"ha":{
"subdir":"hausa_en2ha",
"prefix":"en_ha",
},
"kr":{
"subdir":"kanuri_en2kr",
"prefix":"en_kr",
},
"ti":{
"subdir":"tigrinya_en2ti",
"prefix":"en_ti",
},
}


# ---------------------------
# Utils
# ---------------------------
def read_lines (p :Path )->List [str ]:
    with p .open ("r",encoding ="utf-8")as f :
        return [l .rstrip ("\n")for l in f ]


def looks_like_tsv (path :Path )->bool :
    try :
        with path .open ("r",encoding ="utf-8")as f :
            first =f .readline ()
        return ("\t"in first )and ("id"in first .split ("\t"))
    except Exception :
        return False 


def _get_gpus_flag (use_gpu :bool )->int :
    return 1 if (use_gpu and torch .cuda .is_available ())else 0 


def _min_truncate (a :List [str ],b :List [str ],c :Optional [List [str ]]=None )->Tuple [List [str ],List [str ],Optional [List [str ]]]:
    n =min (len (a ),len (b ),len (c )if c is not None else 10 **18 )
    if len (a )!=n or len (b )!=n or (c is not None and len (c )!=n ):
        print (
        f"[WARN] Length mismatch; truncating to minimum length n={n }: "
        f"sys={len (a )} ref={len (b )} src={(len (c )if c is not None else 'None')}",
        file =sys .stderr 
        )
    a2 =a [:n ]
    b2 =b [:n ]
    c2 =c [:n ]if c is not None else None 
    return a2 ,b2 ,c2 


def compute_bleu_chrf_official (sys_lines :List [str ],ref_lines :List [str ])->Tuple [float ,float ,float ,float ,int ,int ]:
    bleu =sacrebleu .corpus_bleu (sys_lines ,[ref_lines ])
    chrf =sacrebleu .corpus_chrf (
    sys_lines ,
    [ref_lines ],
    beta =3 ,
    eps_smoothing =True ,
    )
    bp =float (getattr (bleu ,"bp",float ("nan")))
    sys_len =int (getattr (bleu ,"sys_len",0 ))
    ref_len =int (getattr (bleu ,"ref_len",0 ))
    ratio =float (sys_len /ref_len )if ref_len >0 else float ("nan")
    return float (bleu .score ),float (chrf .score ),bp ,ratio ,sys_len ,ref_len 


    # ---------------------------
    # TXT-line: read src/ref from LoResMT jsonl
    # ---------------------------
def resolve_loresmt_jsonl (data_root :str ,lang :str ,split :str )->Path :
    if lang not in LANG_PATHS :
        raise ValueError (f"Unsupported lang: {lang }")
    cfg =LANG_PATHS [lang ]
    p =Path (data_root )/cfg ["subdir"]/f"{cfg ['prefix']}_{split }.jsonl"
    if not p .exists ():
        raise FileNotFoundError (f"Cannot find LoResMT jsonl: {p }")
    return p 


def read_src_ref_from_loresmt_jsonl (data_root :str ,lang :str ,split :str )->Tuple [List [str ],List [str ]]:
    'VNM-RAG utility script.'
    p =resolve_loresmt_jsonl (data_root ,lang ,split )

    srcs :List [str ]=[]
    refs :List [str ]=[]
    bad =0 
    first_bad_example =None 

    with p .open ("r",encoding ="utf-8")as f :
        for line_no ,line in enumerate (f ,start =1 ):
            line =line .strip ()
            if not line :
                continue 
            try :
                obj =json .loads (line )
                src =obj .get ("source",obj .get ("src_en",obj .get ("src","")))
                ref =obj .get ("target",obj .get ("tgt",""))
                if src ==""or ref =="":
                    bad +=1 
                    if first_bad_example is None :
                        first_bad_example =f"line {line_no }: missing source/target"
                    continue 
                srcs .append (str (src ))
                refs .append (str (ref ))
            except Exception as e :
                bad +=1 
                if first_bad_example is None :
                    snippet =(line [:200 ]+"…")if len (line )>200 else line 
                    first_bad_example =f"line {line_no }: {type (e ).__name__ }: {e } | snippet={snippet }"

    if not srcs or not refs :
        msg =f"[WARN] read_src_ref_from_loresmt_jsonl got 0 usable lines from {p } (bad={bad })."
        if first_bad_example :
            msg +=f" First bad example: {first_bad_example }"
        print (msg ,file =sys .stderr )
    else :
        print (f"[INFO] TXT-line src/ref from LoResMT jsonl: {p } (n={len (srcs )}, bad={bad })")

    return srcs ,refs 


    # ---------------------------
    # COMET / XCOMET loaders
    # ---------------------------
def load_comet_model (comet_dir :str ,use_gpu :bool )->"RegressionMetric":
    if RegressionMetric is None :
        raise RuntimeError ('VNM-RAG utility script.')
    ckpt =os .path .join (comet_dir ,"checkpoints","model.ckpt")
    enc =os .path .join (comet_dir ,"xlm-roberta-large")
    print ("[INFO] Loading COMET (wmt22-comet-da)...")
    print (f"[INFO]   ckpt: {ckpt }")
    print (f"[INFO]   encoder: {enc }")
    model =RegressionMetric .load_from_checkpoint (
    ckpt ,
    pretrained_model =enc ,
    load_pretrained_weights =False ,
    strict =False ,
    )
    if _get_gpus_flag (use_gpu )>0 :
        model =model .cuda ()
    model .eval ()
    return model 


def load_xcomet_model (xcomet_dir :str ,use_gpu :bool )->"XCOMETMetric":
    if XCOMETMetric is None :
        raise RuntimeError ('VNM-RAG utility script.')
    ckpt =os .path .join (xcomet_dir ,"checkpoints","model.ckpt")
    enc =os .path .join (xcomet_dir ,"xlm-roberta-xl")
    print ("[INFO] Loading COMET-X (XCOMET-XL)...")
    print (f"[INFO]   ckpt: {ckpt }")
    print (f"[INFO]   encoder: {enc }")
    if not os .path .exists (os .path .join (enc ,"config.json")):
        raise FileNotFoundError (f"XCOMET encoder dir is missing config.json: {os .path .join (enc ,'config.json')}")
    model =XCOMETMetric .load_from_checkpoint (
    ckpt ,
    pretrained_model =enc ,
    load_pretrained_weights =False ,
    strict =False ,
    )
    if _get_gpus_flag (use_gpu )>0 :
        model =model .cuda ()
    model .eval ()
    return model 


def compute_comet_system (
comet_model :"RegressionMetric",
srcs :List [str ],
hyps :List [str ],
refs :List [str ],
batch_size :int ,
use_gpu :bool ,
)->float :
    samples =[{"src":s ,"mt":h ,"ref":r }for s ,h ,r in zip (srcs ,hyps ,refs )]
    gpus =_get_gpus_flag (use_gpu )
    result =comet_model .predict (samples ,batch_size =batch_size ,gpus =gpus ,progress_bar =False )
    if isinstance (result ,dict ):
        return float (result .get ("system_score",float ("nan")))
    _ ,sys_score =result 
    return float (sys_score )


def compute_xcomet_system (
xcomet_model :"XCOMETMetric",
srcs :List [str ],
hyps :List [str ],
batch_size :int ,
use_gpu :bool ,
)->float :
    samples =[{"src":s ,"mt":h }for s ,h in zip (srcs ,hyps )]
    gpus =_get_gpus_flag (use_gpu )
    result =xcomet_model .predict (samples ,batch_size =batch_size ,gpus =gpus ,progress_bar =False )
    if isinstance (result ,dict ):
        return float (result .get ("system_score",float ("nan")))
    _ ,sys_score =result 
    return float (sys_score )


    # ---------------------------
    # TSV helpers (optional)
    # ---------------------------
def guess_mt_cols (sys_df :pd .DataFrame ,id_col :str ,src_col :Optional [str ])->List [str ]:
    cols =list (sys_df .columns )
    drop ={id_col }
    if src_col and src_col in cols :
        drop .add (src_col )
    candidates =[
    c for c in cols 
    if c not in drop and (c .startswith ("translation_")or c .endswith ("_en")or c .endswith ("en"))
    ]
    if not candidates :
        candidates =[c for c in cols if c not in drop ]
    return candidates 


def align_tsv (
sys_df :pd .DataFrame ,
ref_df :pd .DataFrame ,
id_col :str ,
ref_col :str ,
src_col :Optional [str ],
mt_col :str ,
)->Tuple [Optional [List [str ]],List [str ],List [str ]]:
    if id_col not in sys_df .columns :
        raise ValueError (f"sys TSV is missing {id_col } ")
    if id_col not in ref_df .columns or ref_col not in ref_df .columns :
        raise ValueError (f"ref TSV must contain columns：{id_col },{ref_col }")

    merged =sys_df .merge (ref_df [[id_col ,ref_col ]],on =id_col ,how ="left")
    merged =merged .dropna (subset =[ref_col ])

    merged [mt_col ]=merged [mt_col ].astype (str )
    merged =merged [merged [mt_col ].str .strip ().astype (bool )]

    hyps =merged [mt_col ].astype (str ).tolist ()
    refs =merged [ref_col ].astype (str ).tolist ()

    srcs =None 
    if src_col and src_col in merged .columns :
        srcs =merged [src_col ].astype (str ).tolist ()

    if len (hyps )!=len (refs )or (srcs is not None and len (srcs )!=len (hyps )):
        raise RuntimeError ('VNM-RAG utility script.')

    return srcs ,hyps ,refs 


def main ()->None :
    ap =argparse .ArgumentParser ()

    # Implementation note.
    ap .add_argument ("--sys",required =True ,help ='VNM-RAG utility script.')
    ap .add_argument ("--lang",required =True ,choices =["ha","kr","ti"])

    # Implementation note.
    ap .add_argument ("--data_root",default =None ,
    help ='VNM-RAG utility script.')
    ap .add_argument ("--split",default ="test",choices =["train","test"])
    ap .add_argument ("--ref",default =None ,help ='VNM-RAG utility script.')
    ap .add_argument ("--src",default =None ,help ='VNM-RAG utility script.')

    # Implementation note.
    ap .add_argument ("--id_col",default ="id")
    ap .add_argument ("--ref_col",default ="en")
    ap .add_argument ("--src_col",default =None )
    ap .add_argument ("--mt_cols",default =None )

    # Implementation note.
    ap .add_argument ("--comet_dir",default =None ,help ='VNM-RAG utility script.')
    ap .add_argument ("--cometx_dir",default =None ,help ='VNM-RAG utility script.')
    ap .add_argument ("--batch_size",type =int ,default =4 )
    ap .add_argument ("--use_gpu",action ="store_true")

    args =ap .parse_args ()

    sys_path =Path (args .sys )
    ref_path =Path (args .ref )if args .ref else None 
    src_path =Path (args .src )if args .src else None 

    tsv_mode =(ref_path is not None and looks_like_tsv (sys_path )and looks_like_tsv (ref_path ))

    lang_name =LANG_NAME .get (args .lang ,args .lang )
    print ("========================================")
    print (f"Target language: {lang_name } ({args .lang })")
    print (f"System file:     {sys_path }")
    print (f"Reference file:  {ref_path if ref_path else '[AUTO from LoResMT jsonl]'}")
    print (f"Source file:     {src_path if src_path else '[AUTO from LoResMT jsonl]'}")
    print (f"Mode:            {'TSV-multi-col'if tsv_mode else 'TXT-line'}")
    print ("========================================\n")

    # ---------------------
    # TXT-line mode
    # ---------------------
    if not tsv_mode :
        hyps =read_lines (sys_path )

        # ref
        if ref_path is not None :
            refs =read_lines (ref_path )
        else :
            _ ,refs =read_src_ref_from_loresmt_jsonl (args .data_root ,args .lang ,args .split )

            # Implementation note.
        hyps ,refs ,_ =_min_truncate (hyps ,refs )

        bleu ,chrf ,bp ,ratio ,hyp_len ,ref_len =compute_bleu_chrf_official (hyps ,refs )
        print ("BLEU (SacreBLEU):")
        print (f"  BLEU = {bleu :.2f}")
        print (f"  BP = {bp :.3f}, ratio = {ratio :.3f}, hyp_len = {hyp_len }, ref_len = {ref_len }\n")
        print ("chrF++ (beta=3):")
        print (f"  chrF = {chrf :.2f}\n")

        # COMET / COMET-X
        if args .comet_dir and args .cometx_dir :
            if src_path is not None :
                srcs =read_lines (src_path )
            else :
                srcs ,_ =read_src_ref_from_loresmt_jsonl (args .data_root ,args .lang ,args .split )

            srcs ,refs ,hyps =_min_truncate (srcs ,refs ,hyps )

            if not srcs :
                print ('VNM-RAG utility script.')
                return 

            comet_model =load_comet_model (args .comet_dir ,args .use_gpu )
            xcomet_model =load_xcomet_model (args .cometx_dir ,args .use_gpu )

            comet_score =compute_comet_system (comet_model ,srcs ,hyps ,refs ,args .batch_size ,args .use_gpu )
            xcomet_score =compute_xcomet_system (xcomet_model ,srcs ,hyps ,args .batch_size ,args .use_gpu )

            print (f"COMET   (wmt22-comet-da): {comet_score :.4f}")
            print (f"COMET-X (XCOMET-XL)     : {xcomet_score :.4f}")
        else :
            if args .comet_dir or args .cometx_dir :
                print ('VNM-RAG utility script.')

        return 

        # ---------------------
        # TSV multi-col mode (optional)
        # ---------------------
    sys_df =pd .read_csv (sys_path ,sep ="\t",dtype =str )
    ref_df =pd .read_csv (ref_path ,sep ="\t",dtype =str )

    src_col =args .src_col if args .src_col else None 
    if src_col and src_col not in sys_df .columns :
        print (f"[WARN] The specified src_col='{src_col }' is not in sys TSV columns; skipping COMET/XCOMET.")
        src_col =None 

    if args .mt_cols :
        mt_cols =[c .strip ()for c in args .mt_cols .split (",")if c .strip ()]
    else :
        mt_cols =guess_mt_cols (sys_df ,args .id_col ,src_col )

    comet_model =None 
    xcomet_model =None 
    if args .comet_dir and args .cometx_dir and src_col :
        comet_model =load_comet_model (args .comet_dir ,args .use_gpu )
        xcomet_model =load_xcomet_model (args .cometx_dir ,args .use_gpu )
    else :
        if args .comet_dir or args .cometx_dir :
            print ('VNM-RAG utility script.')

    rows :List [Dict ]=[]
    print ("============= MULTI-COL RESULT (TSV) =============")
    for mt_col in mt_cols :
        if mt_col not in sys_df .columns :
            continue 

        srcs ,hyps ,refs =align_tsv (sys_df ,ref_df ,args .id_col ,args .ref_col ,src_col ,mt_col )
        bleu ,chrf ,bp ,ratio ,hyp_len ,ref_len =compute_bleu_chrf_official (hyps ,refs )

        print (f"\n[COL] {mt_col }  (N={len (hyps )})")
        print (f"  BLEU = {bleu :.2f} | chrF = {chrf :.2f}")

        comet_score =float ("nan")
        xcomet_score =float ("nan")
        if comet_model is not None and xcomet_model is not None and srcs is not None :
            comet_score =compute_comet_system (comet_model ,srcs ,hyps ,refs ,args .batch_size ,args .use_gpu )
            xcomet_score =compute_xcomet_system (xcomet_model ,srcs ,hyps ,args .batch_size ,args .use_gpu )
            print (f"  COMET   : {comet_score :.4f}")
            print (f"  COMET-X : {xcomet_score :.4f}")

        rows .append ({
        "lang":args .lang ,
        "mt_col":mt_col ,
        "N":len (hyps ),
        "BLEU":round (bleu ,4 ),
        "chrFpp":round (chrf ,4 ),
        "COMET":round (comet_score ,6 )if comet_score ==comet_score else "nan",
        "COMETX":round (xcomet_score ,6 )if xcomet_score ==xcomet_score else "nan",
        })

    if not rows :
        print ('VNM-RAG utility script.')
        return 

    summary_df =pd .DataFrame (rows )
    print ("\n==================== SUMMARY TABLE ====================")
    print (summary_df .to_string (index =False ))


if __name__ =="__main__":
    main ()