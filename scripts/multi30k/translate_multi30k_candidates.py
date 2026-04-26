#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
18_translate_m30k_task1_modes_qwen32b_strongfilter.py

Multi30K task1 (2016) English -> {de/fr/cs} translation with multiple hint modes:
- direct: only src_en
- kw: add local_kw_hint_en
- strong: add prior.strong_hints
- both: add both hints

IMPORTANT: Keep the SAME "close thinking" + postprocess logic as VG script:
  1) system prompt starts with /no_think
  2) tokenizer.apply_chat_template(..., add_generation_prompt=True)
  3) strip <think> blocks/tags

Input JSONL line should contain at least:
- src_en
Optional for kw mode:
- local_kw_hint_en OR local_kw (list)
Optional for strong mode:
- prior: {"strong_hints": ...}

Default input paths (direct/kw):
- Prefer: {data_root}/vl_desc_full_m30k_task1/{lang}/{lang}_m30k_task1_{split}.vl_desc.kw.jsonl
  Fallback: {data_root}/kb_multi30k_task1/{lang}/{lang}_m30k_task1_{split}.jsonl

For strong/both:
- require --input explicitly (a jsonl containing "prior.strong_hints")

Output:
{data_root}/translations_modes_m30k_task1/{lang}/
  {lang}_{split}_{mode}_{model_tag}.txt
"""

import argparse 
import json 
import re 
from pathlib import Path 
from typing import Any ,Dict ,List 

import torch 
from transformers import AutoTokenizer ,AutoModelForCausalLM 


LANG_META ={
"de":{"name_en":"German","tag":"de"},
"fr":{"name_en":"French","tag":"fr"},
"cs":{"name_en":"Czech","tag":"cs"},
}

# ====== close thinking (SAME mechanism as VG) ======
SYSTEM_PROMPT_TEMPLATE =(
"/no_think\n"
"You are a professional translator.\n"
"Your job is to translate the given English sentence into {lang_name}.\n"
"STRICT RULES:\n"
"1) Faithful: Do NOT add objects, attributes, actions, relations not present in source.\n"
"2) Hints are ONLY weak cues for disambiguation; if conflict, follow the source sentence.\n"
"3) Output ONLY the translation in {lang_name}. No explanations.\n"
"4) NEVER output any <think>...</think> content.\n"
)

THINK_BLOCK_RE =re .compile (r"<think>.*?</think>",flags =re .DOTALL |re .IGNORECASE )
THINK_TAG_RE =re .compile (r"</?think>",flags =re .IGNORECASE )

def _strip_think (text :str )->str :
    if not text :
        return ""
    text =THINK_BLOCK_RE .sub ("",text )
    text =THINK_TAG_RE .sub ("",text )
    return text 

def clean_text (s :Any )->str :
    if s is None :
        return ""
    s =str (s ).replace ("\u0000"," ")
    s =_strip_think (s )
    s =re .sub (r"\s+"," ",s ).strip ()
    return s 

def postprocess_translation (model_out :str )->str :
    t =_strip_think (model_out )
    t =t .replace ("\r\n","\n").replace ("\r","\n")
    lines =[ln .strip ()for ln in t .split ("\n")if ln .strip ()]
    if not lines :
        return ""
    return clean_text (lines [0 ])

def build_chat_inputs (tokenizer ,system_prompt :str ,user_prompt :str ,device ,max_input_tokens :int =512 ):
    messages =[
    {"role":"system","content":system_prompt },
    {"role":"user","content":user_prompt },
    ]
    text =tokenizer .apply_chat_template (
    messages ,tokenize =False ,add_generation_prompt =True 
    )
    enc =tokenizer (
    text ,
    return_tensors ="pt",
    truncation =True ,
    max_length =max_input_tokens ,
    padding =False ,
    )
    input_ids =enc ["input_ids"].to (device )
    attention_mask =enc .get ("attention_mask",None )
    if attention_mask is not None :
        attention_mask =attention_mask .to (device )
    return input_ids ,attention_mask 

@torch .inference_mode ()
def generate_one (
model ,
tokenizer ,
system_prompt :str ,
user_prompt :str ,
max_new_tokens :int =128 ,
max_input_tokens :int =512 ,
temperature :float =0.0 ,
top_p :float =1.0 ,
device =None ,
)->str :
    if device is None :
        device =model .device 
    input_ids ,attention_mask =build_chat_inputs (tokenizer ,system_prompt ,user_prompt ,device ,max_input_tokens =max_input_tokens )

    gen_kwargs =dict (
    max_new_tokens =max_new_tokens ,
    do_sample =(temperature >1e-6 ),
    temperature =temperature if temperature >1e-6 else None ,
    top_p =top_p ,
    pad_token_id =tokenizer .eos_token_id ,
    eos_token_id =tokenizer .eos_token_id ,
    )
    gen_kwargs ={k :v for k ,v in gen_kwargs .items ()if v is not None }

    out =model .generate (
    input_ids =input_ids ,
    attention_mask =attention_mask ,
    **gen_kwargs 
    )
    gen_ids =out [0 ][input_ids .shape [1 ]:]
    raw =tokenizer .decode (gen_ids ,skip_special_tokens =True )
    return postprocess_translation (raw )

def load_jsonl (path :Path )->List [Dict [str ,Any ]]:
    data =[]
    with path .open ("r",encoding ="utf-8")as f :
        for line in f :
            line =line .strip ()
            if not line :
                continue 
            data .append (json .loads (line ))
    return data 

def resolve_default_input (data_root :Path ,lang :str ,split :str ,mode :str )->Path :
    """
    direct/kw: prefer vl_desc kw file, fallback to kb jsonl.
    strong/both: require --input.
    """
    if mode in ("strong","both"):
        raise FileNotFoundError ("Mode strong/both requires --input (a file containing prior.strong_hints).")

    cand1 =data_root /"vl_desc_full_m30k_task1"/lang /f"{lang }_m30k_task1_{split }.vl_desc.kw.jsonl"
    cand2 =data_root /"vl_desc_full_m30k_task1"/lang /f"{lang }_m30k_task1_{split }.vl_desc.jsonl"
    cand3 =data_root /"kb_multi30k_task1"/lang /f"{lang }_m30k_task1_{split }.jsonl"

    for p in [cand1 ,cand2 ,cand3 ]:
        if p .is_file ():
            return p 
    raise FileNotFoundError (f"Cannot find default input for lang={lang } split={split }. Tried:\n{cand1 }\n{cand2 }\n{cand3 }")

    # =========================
    # strong_hints filtering (SAME as VG)
    # =========================

_STOPWORDS ={
"a","an","the","on","in","at","of","to","for","from","with","and","or","as","is","are","was","were",
"this","that","these","those","it","its","his","her","their","there","here","into","over","under",
"around","near","by","up","down","left","right","top","bottom"
}
_WORD_RE =re .compile (r"[a-zA-Z]+")

def _src_keywords_en (src_en :str )->List [str ]:
    s =clean_text (src_en ).lower ()
    toks =_WORD_RE .findall (s )
    out =[]
    for t in toks :
        if len (t )<3 :
            continue 
        if t in _STOPWORDS :
            continue 
        out .append (t )
    seen =set ()
    uniq =[]
    for t in out :
        if t not in seen :
            uniq .append (t )
            seen .add (t )
    return uniq [:20 ]

def _looks_bad_text (s :str )->bool :
    if not s :
        return True 
    if "(none)"in s .lower ():
        return True 
    if "�"in s :
        return True 
    for ch in s :
        o =ord (ch )
        if 0x1F000 <=o <=0x1FAFF :
            return True 
    return False 

def _parse_candidates_from_strong_hints (strong_hints :str )->List [str ]:
    s =clean_text (strong_hints )
    if not s :
        return []
    tail =s .split (":")[-1 ]if ":"in s else s 
    parts =[clean_text (x )for x in tail .split (",")]
    return [x for x in parts if x ]

def _strong_hints_should_use (sample :Dict [str ,Any ],strong_text :str )->bool :
    st =clean_text (strong_text )
    if not st :
        return False 
    if _looks_bad_text (st ):
        return False 
    if len (st )>280 :
        return False 

    prior =sample .get ("prior",None )
    if isinstance (prior ,dict ):
        lex =prior .get ("lexicon",None )
        if isinstance (lex ,dict )and len (lex )>0 :
            lex_keys =[clean_text (k ).lower ()for k in lex .keys ()if clean_text (k )]
            src_kw =_src_keywords_en (sample .get ("src_en",""))
            if src_kw and lex_keys :
                if len (set (src_kw ).intersection (set (lex_keys )))==0 :
                    return False 

    cands =_parse_candidates_from_strong_hints (st )
    if len (cands )>25 :
        return False 
    for c in cands :
        if len (c )>40 :
            return False 
    return True 

def build_strong_hints (sample :Dict [str ,Any ])->str :
    prior =sample .get ("prior",None )
    if not isinstance (prior ,dict ):
        return ""

    sh =prior .get ("strong_hints",None )

    if isinstance (sh ,str ):
        strong_text =clean_text (sh )
        return strong_text if _strong_hints_should_use (sample ,strong_text )else ""

    if not isinstance (sh ,dict ):
        return ""

    objs =sh .get ("objects",[])
    attrs =sh .get ("attributes",[])
    parts =sh .get ("parts",[])

    def _norm_list (x ):
        if not isinstance (x ,list ):
            return []
        out =[]
        for t in x :
            tt =clean_text (t ).lower ()
            if tt :
                out .append (tt )
        return out 

    objs =_norm_list (objs )[:12 ]
    attrs =_norm_list (attrs )[:12 ]
    parts =_norm_list (parts )[:12 ]

    if not objs and not attrs and not parts :
        return ""

    lines =[]
    if objs :
        lines .append ("objects: "+", ".join (objs ))
    if attrs :
        lines .append ("attributes: "+", ".join (attrs ))
    if parts :
        lines .append ("parts: "+", ".join (parts ))

    strong_text ="\n".join (lines ).strip ()
    return strong_text if _strong_hints_should_use (sample ,strong_text )else ""

def get_kw_hint (sample :Dict [str ,Any ])->str :
    s =clean_text (sample .get ("local_kw_hint_en",""))
    if s :
        return s 

    kw =sample .get ("local_kw",None )
    if isinstance (kw ,list )and kw :
        kk =[clean_text (x ).lower ()for x in kw if clean_text (x )]
        kk =kk [:20 ]
        if kk :
            return "Local visual keywords (for disambiguation only): "+", ".join (kk )
    return ""

def build_user_prompt (mode :str ,src_en :str ,lang_name :str ,kw_hint :str ,strong_hint :str )->str :
    base =(
    "SOURCE (English):\n"
    f"{src_en }\n\n"
    )

    if mode =="direct":
        return base +f"Translate into {lang_name }."
    elif mode =="kw":
        return (
        base 
        +"HINT (local visual keywords; optional):\n"
        +f"{kw_hint }\n\n"
        +f"Translate into {lang_name }."
        )
    elif mode =="strong":
        return (
        base 
        +"HINT (retrieved strong hints; copy-only, disambiguation only; optional):\n"
        +f"{strong_hint }\n\n"
        +f"Translate into {lang_name }."
        )
    else :# both
        return (
        base 
        +"HINT (local visual keywords; optional):\n"
        +f"{kw_hint }\n\n"
        +"HINT (retrieved strong hints; copy-only, disambiguation only; optional):\n"
        +f"{strong_hint }\n\n"
        +f"Translate into {lang_name }."
        )

def main ():
    parser =argparse .ArgumentParser ()
    parser .add_argument ("--data_root",type =str ,default =None )
    parser .add_argument ("--lang",type =str ,required =True ,help ="de / fr / cs")
    parser .add_argument ("--split",type =str ,required =True ,help ="e.g., test_2016_flickr (task1)")
    parser .add_argument ("--mode",type =str ,required =True ,choices =["direct","kw","strong","both"])
    parser .add_argument ("--model_path",type =str ,default =None )
    parser .add_argument ("--input",type =str ,default ="",help ="optional input jsonl path; if empty, use default resolver (direct/kw only)")
    parser .add_argument ("--out_dir",type =str ,default ="",help ="optional output dir; default: {data_root}/translations_modes_m30k_task1/{lang}")
    parser .add_argument ("--out_name",type =str ,default ="",help ="optional output filename")
    parser .add_argument ("--max_new_tokens",type =int ,default =128 )
    parser .add_argument ("--max_input_tokens",type =int ,default =512 )
    parser .add_argument ("--temperature",type =float ,default =0.0 )
    parser .add_argument ("--top_p",type =float ,default =1.0 )
    parser .add_argument ("--device",type =str ,default ="cuda")
    parser .add_argument ("--max_samples",type =int ,default =-1 )
    args =parser .parse_args ()

    assert args .lang in LANG_META ,f"Unsupported lang: {args .lang }"
    meta =LANG_META [args .lang ]
    lang_name =meta ["name_en"]

    data_root =Path (args .data_root ).resolve ()

    if args .input :
        in_path =Path (args .input ).resolve ()
    else :
        in_path =resolve_default_input (data_root ,args .lang ,args .split ,args .mode )

    assert in_path .is_file (),f"Input not found: {in_path }"

    out_dir =Path (args .out_dir ).resolve ()if args .out_dir else (data_root /"translations_modes_m30k_task1"/args .lang )
    out_dir .mkdir (parents =True ,exist_ok =True )

    model_tag =Path (args .model_path ).name .replace ("/","_")
    out_name =args .out_name or f"{args .lang }_{args .split }_{args .mode }_{model_tag }.txt"
    out_path =out_dir /out_name 

    print (f"[INFO] lang={args .lang } split={args .split } mode={args .mode }")
    print (f"[INFO] input : {in_path }")
    print (f"[INFO] output: {out_path }")
    print (f"[INFO] model : {args .model_path }")

    device =torch .device (args .device )

    tokenizer =AutoTokenizer .from_pretrained (args .model_path ,trust_remote_code =True )
    model =AutoModelForCausalLM .from_pretrained (
    args .model_path ,
    device_map ="auto",
    torch_dtype =torch .float16 ,
    trust_remote_code =True ,
    )
    model .eval ()

    samples =load_jsonl (in_path )
    if args .max_samples is not None and args .max_samples >0 :
        samples =samples [:args .max_samples ]

    system_prompt =SYSTEM_PROMPT_TEMPLATE .format (lang_name =lang_name )

    n_missing_kw =0 
    n_missing_strong =0 

    with out_path .open ("w",encoding ="utf-8")as fw :
        for i ,sample in enumerate (samples ):
            src_en =clean_text (sample .get ("src_en",sample .get ("en",sample .get ("src",""))))

            kw_hint =get_kw_hint (sample )if args .mode in ("kw","both")else ""
            strong_hint =build_strong_hints (sample )if args .mode in ("strong","both")else ""

            if args .mode in ("kw","both")and not kw_hint :
                n_missing_kw +=1 
            if args .mode in ("strong","both")and not strong_hint :
                n_missing_strong +=1 

            user_prompt =build_user_prompt (
            mode =args .mode ,
            src_en =src_en ,
            lang_name =lang_name ,
            kw_hint =kw_hint ,
            strong_hint =strong_hint ,
            )

            hyp =generate_one (
            model =model ,
            tokenizer =tokenizer ,
            system_prompt =system_prompt ,
            user_prompt =user_prompt ,
            max_new_tokens =args .max_new_tokens ,
            max_input_tokens =args .max_input_tokens ,
            temperature =args .temperature ,
            top_p =args .top_p ,
            device =device ,
            )
            fw .write (hyp +"\n")

            if (i +1 )%50 ==0 :
                print (f"[PROGRESS] {i +1 }/{len (samples )}")

    print (f"[DONE] saved: {out_path }")
    if args .mode in ("kw","both"):
        print (f"[STAT] missing kw_hint: {n_missing_kw }/{len (samples )}")
    if args .mode in ("strong","both"):
        print (f"[STAT] missing strong_hints(after filter): {n_missing_strong }/{len (samples )}")


if __name__ =="__main__":
    main ()
