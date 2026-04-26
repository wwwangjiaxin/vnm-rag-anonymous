#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
17_distill_prior_strong_hints.py

From retrieved neighbors (topK), distill "prior strong hints" via an LLM (language_model),
producing:
  sample["prior"] = {
      "src_keywords": [...],
      "lexicon": {kw: [candidates...]},
      "strong_hints": "Candidate target words/phrases (copy-only, disambiguation only): ...",
      "debug_raw": "<raw model output>"
  }
  sample["meta_distill"] = {retrieval, alpha, topk, prior_k, model}

Input file naming (under in_root/<lang>/):
  - {split}_from_train_text_top{topk}.jsonl
  - {split}_from_train_img_top{topk}.jsonl
  - {split}_from_train_fusion_a{alpha:.2f}_top{topk}.jsonl

Output file naming (under out_root/<lang>/):
  - {split}_from_train_{...}.prior_k{prior_k}.jsonl

Key requirements:
- Use Qwen-style "/no_think" to disable thinking (same style as the translation script).
- Robust JSON extraction even if model adds extra text.
- Resume supported: skip already-processed samples by (split, sample_index).

Example:
  CUDA_VISIBLE_DEVICES=6 python scripts/17_distill_prior_strong_hints.py \
    --langs bn,ha,hi,ma --split challenge --run_all \
    --in_root /path/to/resource \
    --out_root /path/to/resource \
    --model_path /path/to/resource \
    --topk 20 --prior_k 8 --batch_size 8 --max_new_tokens 96 --temperature 0.0 --resume
"""

import argparse 
import json 
import os 
import re 
from pathlib import Path 
from typing import Any ,Dict ,List ,Optional ,Tuple 

import torch 
from transformers import AutoTokenizer ,AutoModelForCausalLM 


# -----------------------------
#   Qwen "no think" prompt
# -----------------------------
SYSTEM_PROMPT =(
"/no_think\n"
"You are a bilingual lexicon distillation assistant.\n"
"Your ONLY job: output ONE valid JSON object, and NOTHING else.\n"
"No explanations. No markdown. No extra text.\n"
"The JSON must have keys: src_keywords, lexicon.\n"
"src_keywords: a list of 3-8 short English content words from src_en (nouns/adjectives), lowercase.\n"
"lexicon: a dict mapping each keyword -> a list (0-5) of candidate target-language words/phrases.\n"
"Candidates MUST be copied from the provided target sentences (tgt_train) or be their short contiguous sub-phrases.\n"
"Do NOT invent words. Do NOT output English candidates.\n"
"If none found, output an empty list.\n"
)

# light postprocess to strip any accidental thinking tags
_THINK_RE =re .compile (r"<think>.*?</think>",re .DOTALL |re .IGNORECASE )


def strip_think (text :str )->str :
    if not text :
        return ""
    text =_THINK_RE .sub ("",text )
    # also strip possible variants
    text =text .replace ("</think>","").replace ("<think>","")
    return text .strip ()


def build_chat_batch (tokenizer ,system_prompt :str ,user_prompts :List [str ],device )->Tuple [torch .Tensor ,torch .Tensor ]:
    texts =[]
    for up in user_prompts :
        messages =[
        {"role":"system","content":system_prompt },
        {"role":"user","content":up },
        ]
        t =tokenizer .apply_chat_template (messages ,tokenize =False ,add_generation_prompt =True )
        texts .append (t )

    enc =tokenizer (
    texts ,
    return_tensors ="pt",
    padding =True ,
    truncation =True ,
    max_length =max_input_tokens ,
    )
    input_ids =enc ["input_ids"].to (device )
    attention_mask =enc .get ("attention_mask",None )
    if attention_mask is not None :
        attention_mask =attention_mask .to (device )
    return input_ids ,attention_mask 


@torch .inference_mode ()
def generate_batch (
model ,
tokenizer ,
system_prompt :str ,
user_prompts :List [str ],
max_new_tokens :int ,
temperature :float ,
top_p :float ,
device ,
)->List [str ]:
    input_ids ,attention_mask =build_chat_batch (tokenizer ,system_prompt ,user_prompts ,device )

    gen_kwargs =dict (
    max_new_tokens =max_new_tokens ,
    do_sample =(temperature >1e-6 ),
    temperature =temperature if temperature >1e-6 else None ,
    top_p =top_p ,
    pad_token_id =tokenizer .eos_token_id ,
    eos_token_id =tokenizer .eos_token_id ,
    )
    gen_kwargs ={k :v for k ,v in gen_kwargs .items ()if v is not None }

    out =model .generate (input_ids =input_ids ,attention_mask =attention_mask ,**gen_kwargs )

    results :List [str ]=[]
    for i in range (out .shape [0 ]):
        gen_ids =out [i ][input_ids .shape [1 ]:]
        raw =tokenizer .decode (gen_ids ,skip_special_tokens =True )
        results .append (strip_think (raw ))
    return results 


def iter_jsonl (path :Path ):
    with path .open ("r",encoding ="utf-8")as f :
        for line in f :
            s =line .strip ()
            if not s :
                continue 
            yield json .loads (s )


def load_done_keys (out_path :Path )->set :
    done =set ()
    if not out_path .exists ():
        return done 
    try :
        with out_path .open ("r",encoding ="utf-8")as f :
            for line in f :
                s =line .strip ()
                if not s :
                    continue 
                try :
                    obj =json .loads (s )
                    k =(obj .get ("split",""),int (obj .get ("sample_index",-1 )))
                    done .add (k )
                except Exception :
                    continue 
    except Exception :
        return done 
    return done 


def extract_first_json_obj (text :str )->Optional [Dict [str ,Any ]]:
    """
    Robustly extract the first JSON object from a possibly messy output.
    """
    if not text :
        return None 

        # Fast path: whole string is JSON
    t =text .strip ()
    try :
        obj =json .loads (t )
        if isinstance (obj ,dict ):
            return obj 
    except Exception :
        pass 

        # Brace-matching extraction
    start =t .find ("{")
    if start <0 :
        return None 
    stack =0 
    end =-1 
    for i in range (start ,len (t )):
        if t [i ]=="{":
            stack +=1 
        elif t [i ]=="}":
            stack -=1 
            if stack ==0 :
                end =i 
                break 
    if end <0 :
        return None 

    chunk =t [start :end +1 ]
    try :
        obj =json .loads (chunk )
        if isinstance (obj ,dict ):
            return obj 
    except Exception :
        return None 
    return None 


def normalize_candidates (cands :List [str ],max_items :int =12 )->List [str ]:
    out =[]
    seen =set ()
    for x in cands :
        if not x :
            continue 
        xx =re .sub (r"\s+"," ",str (x ).strip ())
        if not xx :
            continue 
        if xx in seen :
            continue 
        seen .add (xx )
        out .append (xx )
        if len (out )>=max_items :
            break 
    return out 


def build_user_prompt (sample :Dict [str ,Any ],tgt_lang :str ,prior_k :int )->str :
    src_en =(sample .get ("src_en")or "").strip ()
    retrieved =sample .get ("retrieved")or []
    retrieved =retrieved [:prior_k ]

    lines =[]
    lines .append (f"Target language code: {tgt_lang }")
    lines .append (f"src_en: {src_en }")
    lines .append ("")
    lines .append ("Retrieved neighbors (each has en_text and tgt_train):")
    for j ,r in enumerate (retrieved ,start =1 ):
        en_text =(r .get ("en_text")or "").strip ()
        tgt_train =(r .get ("tgt_train")or "").strip ()
        # keep it concise to avoid long context explosions
        if len (en_text )>200 :
            en_text =en_text [:200 ]
        if len (tgt_train )>260 :
            tgt_train =tgt_train [:260 ]
        lines .append (f"[{j }] en_text: {en_text }")
        lines .append (f"[{j }] tgt_train: {tgt_train }")
    lines .append ("")
    lines .append (
    "Return ONE JSON object ONLY, with keys:\n"
    '  "src_keywords": [...],\n'
    '  "lexicon": {keyword: [candidates...]}\n'
    "Rules:\n"
    "- src_keywords: 3-8 lowercase English content words from src_en.\n"
    "- lexicon candidates MUST be copied from tgt_train (or short contiguous sub-phrases).\n"
    "- Do NOT invent anything. If no candidate for a keyword, use [].\n"
    )
    return "\n".join (lines )


def make_strong_hints (lexicon :Dict [str ,List [str ]],max_total :int =12 )->str :
    all_cands =[]
    for _ ,vs in lexicon .items ():
        if isinstance (vs ,list ):
            all_cands .extend ([str (x )for x in vs ])
    uniq =normalize_candidates (all_cands ,max_items =max_total )
    if not uniq :
        return "Candidate target words/phrases (copy-only, disambiguation only): (none)"
    return "Candidate target words/phrases (copy-only, disambiguation only): "+", ".join (uniq )


def ensure_parent (p :Path ):
    p .parent .mkdir (parents =True ,exist_ok =True )


def resolve_infile (in_root :Path ,lang :str ,split :str ,retrieval :str ,topk :int ,alpha :Optional [float ])->Path :
    if retrieval =="text":
        name =f"{split }_from_train_text_top{topk }.jsonl"
    elif retrieval =="img":
        name =f"{split }_from_train_img_top{topk }.jsonl"
    elif retrieval =="fusion":
        assert alpha is not None 
        name =f"{split }_from_train_fusion_a{alpha :.2f}_top{topk }.jsonl"
    else :
        raise ValueError (f"Unknown retrieval: {retrieval }")
    return in_root /lang /name 


def resolve_outfile (out_root :Path ,lang :str ,split :str ,retrieval :str ,topk :int ,prior_k :int ,alpha :Optional [float ])->Path :
    if retrieval =="text":
        base =f"{split }_from_train_text_top{topk }.prior_k{prior_k }.jsonl"
    elif retrieval =="img":
        base =f"{split }_from_train_img_top{topk }.prior_k{prior_k }.jsonl"
    elif retrieval =="fusion":
        assert alpha is not None 
        base =f"{split }_from_train_fusion_a{alpha :.2f}_top{topk }.prior_k{prior_k }.jsonl"
    else :
        raise ValueError (f"Unknown retrieval: {retrieval }")
    return out_root /lang /base 


def parse_args ():
    ap =argparse .ArgumentParser ()
    ap .add_argument ("--lang",type =str ,default =None ,help ="single language code, e.g., bn")
    ap .add_argument ("--langs",type =str ,default =None ,help ="comma-separated langs, e.g., bn,ha,hi,ma")
    ap .add_argument ("--split",type =str ,required =True ,choices =["dev","test","challenge"])

    ap .add_argument ("--retrieval",type =str ,default ="fusion",
    choices =["text","img","fusion","all"],help ="retrieval type")
    ap .add_argument ("--run_all",action ="store_true",
    help ="if set, run: text, img, fusion(alphas)")
    ap .add_argument ("--alphas",type =str ,default ="0.3,0.5,0.7,0.9",
    help ="fusion alphas, comma-separated")
    ap .add_argument ("--alpha",type =float ,default =0.30 ,help ="single fusion alpha (when retrieval=fusion)")

    ap .add_argument ("--topk",type =int ,default =4 )
    ap .add_argument ("--prior_k",type =int ,default =4 )

    ap .add_argument ("--in_root",type =str ,default =None )
    ap .add_argument ("--out_root",type =str ,default =None )

    ap .add_argument ("--model_path",type =str ,required =True )
    ap .add_argument ("--batch_size",type =int ,default =4 )
    ap .add_argument ("--max_new_tokens",type =int ,default =96 )
    ap .add_argument ("--temperature",type =float ,default =0.0 )
    ap .add_argument ("--top_p",type =float ,default =1.0 )

    ap .add_argument ("--resume",action ="store_true")
    ap .add_argument ("--dtype",type =str ,default ="bfloat16",choices =["bfloat16","float16","float32"])
    return ap .parse_args ()


def pick_langs (args )->List [str ]:
    if args .langs :
        return [x .strip ()for x in args .langs .split (",")if x .strip ()]
    if args .lang :
        return [args .lang .strip ()]
    raise ValueError ("Please provide --lang or --langs")


def main ():
    args =parse_args ()
    langs =pick_langs (args )

    in_root =Path (args .in_root )
    out_root =Path (args .out_root )

    if args .dtype =="bfloat16":
        torch_dtype =torch .bfloat16 
    elif args .dtype =="float16":
        torch_dtype =torch .float16 
    else :
        torch_dtype =torch .float32 

    device =torch .device ("cuda"if torch .cuda .is_available ()else "cpu")

    print (f"[INFO] model_path: {args .model_path }")
    print (f"[INFO] dtype: {args .dtype }")
    tokenizer =AutoTokenizer .from_pretrained (args .model_path ,trust_remote_code =True )
    model =AutoModelForCausalLM .from_pretrained (
    args .model_path ,
    torch_dtype =torch_dtype ,
    device_map ="auto",
    trust_remote_code =True ,
    )
    model .eval ()

    # decide runs
    fusion_alphas =[float (x )for x in args .alphas .split (",")if x .strip ()]
    runs :List [Tuple [str ,Optional [float ]]]=[]

    if args .run_all or args .retrieval =="all":
        runs .append (("text",None ))
        runs .append (("img",None ))
        for a in fusion_alphas :
            runs .append (("fusion",a ))
    else :
        if args .retrieval =="fusion":
            runs .append (("fusion",float (args .alpha )))
        else :
            runs .append ((args .retrieval ,None ))

    for lang in langs :
        for retrieval ,alpha in runs :
            in_path =resolve_infile (in_root ,lang ,args .split ,retrieval ,args .topk ,alpha )
            out_path =resolve_outfile (out_root ,lang ,args .split ,retrieval ,args .topk ,args .prior_k ,alpha )
            ensure_parent (out_path )

            if not in_path .exists ():
                print (f"[WARN] input not found, skip: {in_path }")
                continue 

            done =load_done_keys (out_path )if args .resume else set ()
            n_done =len (done )
            print ("="*80 )
            print (f"[INFO] lang={lang } split={args .split } retrieval={retrieval } alpha={alpha }")
            print (f"[INFO] input:  {in_path }")
            print (f"[INFO] output: {out_path }")
            if args .resume :
                print (f"[INFO] resume: already done {n_done } samples")

            buf_out =out_path .open ("a",encoding ="utf-8")
            batch_samples :List [Dict [str ,Any ]]=[]
            batch_prompts :List [str ]=[]

            def flush_batch ():
                nonlocal batch_samples ,batch_prompts 
                if not batch_samples :
                    return 

                outs =generate_batch (
                model =model ,
                tokenizer =tokenizer ,
                system_prompt =SYSTEM_PROMPT ,
                user_prompts =batch_prompts ,
                max_new_tokens =args .max_new_tokens ,
                temperature =args .temperature ,
                top_p =args .top_p ,
                device =device ,
                )

                for sample ,raw in zip (batch_samples ,outs ):
                    parsed =extract_first_json_obj (raw )

                    # If parse failed, do a short retry with stricter reminder
                    if parsed is None :
                        retry_user =batch_prompts [0 ]+"\n\nREMINDER: Output ONE JSON object ONLY. No extra text."
                        retry_out =generate_batch (
                        model =model ,
                        tokenizer =tokenizer ,
                        system_prompt =SYSTEM_PROMPT ,
                        user_prompts =[retry_user ],
                        max_new_tokens =max (128 ,args .max_new_tokens ),
                        temperature =0.0 ,
                        top_p =1.0 ,
                        device =device ,
                        )[0 ]
                        parsed =extract_first_json_obj (retry_out )
                        raw =retry_out 

                    if parsed is None :
                    # fallback empty
                        parsed ={"src_keywords":[],"lexicon":{}}

                    src_keywords =parsed .get ("src_keywords",[])
                    lexicon =parsed .get ("lexicon",{})
                    if not isinstance (src_keywords ,list ):
                        src_keywords =[]
                    if not isinstance (lexicon ,dict ):
                        lexicon ={}

                        # force list values
                    clean_lexicon :Dict [str ,List [str ]]={}
                    for k ,v in lexicon .items ():
                        kk =str (k ).strip ().lower ()
                        if not kk :
                            continue 
                        if isinstance (v ,list ):
                            vv =[str (x ).strip ()for x in v if str (x ).strip ()]
                        else :
                            vv =[]
                            # small cap
                        vv =vv [:5 ]
                        clean_lexicon [kk ]=vv 

                    strong_hints =make_strong_hints (clean_lexicon )

                    sample ["prior"]={
                    "src_keywords":[str (x ).strip ().lower ()for x in src_keywords if str (x ).strip ()][:8 ],
                    "lexicon":clean_lexicon ,
                    "strong_hints":strong_hints ,
                    "debug_raw":raw [:4000 ],# keep it bounded
                    }
                    sample ["meta_distill"]={
                    "retrieval":retrieval ,
                    "alpha":float (alpha )if alpha is not None else None ,
                    "topk":int (args .topk ),
                    "prior_k":int (args .prior_k ),
                    "model":Path (args .model_path ).name ,
                    }

                    buf_out .write (json .dumps (sample ,ensure_ascii =False )+"\n")

                buf_out .flush ()
                batch_samples =[]
                batch_prompts =[]

            for sample in iter_jsonl (in_path ):
                key =(sample .get ("split",""),int (sample .get ("sample_index",-1 )))
                if args .resume and key in done :
                    continue 

                user_prompt =build_user_prompt (sample ,tgt_lang =lang ,prior_k =args .prior_k )
                batch_samples .append (sample )
                batch_prompts .append (user_prompt )

                if len (batch_samples )>=args .batch_size :
                    flush_batch ()

            flush_batch ()
            buf_out .close ()

            print (f"[OK] finished: {out_path }")

    print ("[ALL DONE]")


if __name__ =="__main__":
    main ()
