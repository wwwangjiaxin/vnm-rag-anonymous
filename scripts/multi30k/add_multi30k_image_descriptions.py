#!/usr/bin/env python
# -*- coding: utf-8 -*-

'VNM-RAG utility script.'

import os 
import re 
import json 
import argparse 
from typing import Any ,Dict ,List ,Optional 

from PIL import Image 
from tqdm import tqdm 
import torch 


def eprint (*args ,**kwargs ):
    print (*args ,**kwargs ,flush =True )


def resolve_input_path (kb_root :str ,lang :str ,split :str )->str :
    """
    Multi30K task1 naming:
      {kb_root}/{lang}/{lang}_m30k_task1_train.jsonl
      {kb_root}/{lang}/{lang}_m30k_task1_test_2016_flickr.jsonl
    """
    lang_dir =os .path .join (kb_root ,lang )
    cand =os .path .join (lang_dir ,f"{lang }_m30k_task1_{split }.jsonl")
    if os .path .isfile (cand ):
        return cand 

        # fallback: scan
    if os .path .isdir (lang_dir ):
        for fn in os .listdir (lang_dir ):
            if fn .endswith (".jsonl")and fn .startswith (f"{lang }_m30k_task1_")and split in fn :
                return os .path .join (lang_dir ,fn )

    raise FileNotFoundError (f"Cannot find input jsonl for lang={lang } split={split } under {lang_dir }")


def resolve_image_path (images_root :str ,image_id :Any )->Optional [str ]:
    base =str (image_id )
    exts =[".jpg",".jpeg",".png",".webp"]
    for ext in exts :
        p =os .path .join (images_root ,base +ext )
        if os .path .isfile (p ):
            return p 
    p2 =os .path .join (images_root ,base )# if already has extension
    if os .path .isfile (p2 ):
        return p2 
    return None 


def extract_json_obj (text :str )->Optional [Dict [str ,Any ]]:
    t =text .strip ()
    t =re .sub (r"^```(?:json)?","",t ).strip ()
    t =re .sub (r"```$","",t ).strip ()
    try :
        return json .loads (t )
    except Exception :
        pass 
    m =re .search (r"\{.*\}",t ,flags =re .DOTALL )
    if not m :
        return None 
    try :
        return json .loads (m .group (0 ))
    except Exception :
        return None 


def clean_text (s :str )->str :
    s =s .replace ("\r"," ").replace ("\n"," ").strip ()
    s =re .sub (r"\s+"," ",s )
    return s 


@torch .inference_mode ()
def run_batch (model ,processor ,batch_imgs :List [Image .Image ],batch_src :List [str ],max_new_tokens :int ):
    'VNM-RAG utility script.'
    results :List [Dict [str ,Any ]]=[]

    for img ,src_en in zip (batch_imgs ,batch_src ):
        prompt =(
        "You are a vision assistant.\n"
        "Task: Look ONLY at the provided full image.\n"
        "1) Write a short English caption describing the MAIN visible object(s) in this image (<= 15 words).\n"
        "2) Extract 5-12 lowercase keywords from that caption (nouns/adjectives), no stopwords.\n"
        "Return ONLY a compact JSON object with keys:\n"
        '  "caption_en": string,\n'
        '  "keywords_en": list of strings.\n'
        "No extra text.\n"
        )
        if src_en :
            prompt +=f'\nReference English phrase (may help): "{src_en }"\n'

        messages =[
        {
        "role":"user",
        "content":[
        {"type":"image","image":img },
        {"type":"text","text":prompt },
        ],
        }
        ]

        text =processor .apply_chat_template (messages ,tokenize =False ,add_generation_prompt =True )
        inputs =processor (
        text =[text ],
        images =[img ],
        padding =True ,
        return_tensors ="pt",
        )
        inputs ={k :v .to (model .device )for k ,v in inputs .items ()}

        gen_ids =model .generate (
        **inputs ,
        max_new_tokens =max_new_tokens ,
        do_sample =False ,
        temperature =0.0 ,
        top_p =1.0 ,
        )
        out =processor .batch_decode (gen_ids ,skip_special_tokens =True )[0 ]

        obj =extract_json_obj (out )
        if obj is None :
            obj ={"caption_en":"","keywords_en":[]}

        cap =clean_text (str (obj .get ("caption_en",""))[:300 ])
        kws =obj .get ("keywords_en",[])
        if not isinstance (kws ,list ):
            kws =[]

        kws2 =[]
        for k in kws :
            kk =clean_text (str (k ).lower ())
            kk =re .sub (r"[^a-z0-9 \-]","",kk ).strip ()
            if kk :
                kws2 .append (kk )
        kws2 =kws2 [:20 ]

        results .append ({"caption_en":cap ,"keywords_en":kws2 })

    return results 


def main ():
    ap =argparse .ArgumentParser ()
    ap .add_argument ("--lang",required =True ,help ="de/fr/cs")
    ap .add_argument ("--split",required =True ,choices =["train","test_2016_flickr"])
    ap .add_argument ("--model_path",required =True ,help ="path to vision_language_model")

    # keep the same style as VG script: one --root, with overridable sub-roots
    ap .add_argument ("--data_root",default =None )
    ap .add_argument ("--root",default =None )
    ap .add_argument ("--kb_root",default ="",help ="default: {root}/kb_multi30k_task1")
    ap .add_argument ("--images_root",default ="",help ="default: {root}/images_multi30k")
    ap .add_argument ("--out_root",default ="",help ="default: {root}/vl_desc_full_m30k_task1")

    ap .add_argument ("--batch_size",type =int ,default =4 )
    ap .add_argument ("--max_new_tokens",type =int ,default =96 )
    ap .add_argument ("--resume",action ="store_true")
    args =ap .parse_args ()

    kb_root =args .kb_root or os .path .join (args .root ,"kb_multi30k_task1")
    images_root =args .images_root or os .path .join (args .root ,"images_multi30k")
    out_root =args .out_root or os .path .join (args .root ,"vl_desc_full_m30k_task1")

    os .makedirs (os .path .join (out_root ,args .lang ),exist_ok =True )

    in_path =resolve_input_path (kb_root ,args .lang ,args .split )
    out_path =os .path .join (out_root ,args .lang ,f"{args .lang }_m30k_task1_{args .split }.vl_desc.jsonl")
    tmp_path =out_path +".tmp"

    eprint (f"[INFO] input:  {in_path }")
    eprint (f"[INFO] output: {out_path }")
    eprint (f"[INFO] images: {images_root }")
    eprint (f"[INFO] model:  {args .model_path }")

    # ---- Load Qwen3-VL (same pattern) ----
    try :
        from transformers import AutoProcessor 
        from transformers import Qwen3VLForConditionalGeneration # type: ignore
    except Exception as ex :
        raise RuntimeError (
        "Your transformers version does NOT support Qwen3-VL.\n"
        "Please upgrade transformers to a version that includes Qwen3VLForConditionalGeneration.\n"
        f"Original import error: {ex }"
        )

    processor =AutoProcessor .from_pretrained (args .model_path ,trust_remote_code =True )
    model =Qwen3VLForConditionalGeneration .from_pretrained (
    args .model_path ,
    torch_dtype =torch .bfloat16 ,
    device_map ="auto",
    trust_remote_code =True ,
    )
    model .eval ()

    # ---- Resume logic (by sample_index) ----
    done_indices =set ()
    if args .resume and os .path .isfile (out_path ):
        eprint (f"[INFO] resume from existing output: {out_path }")
        with open (out_path ,"r",encoding ="utf-8")as rf :
            for line in rf :
                line =line .strip ()
                if not line :
                    continue 
                try :
                    obj =json .loads (line )
                    si =obj .get ("sample_index",None )
                    if isinstance (si ,int ):
                        done_indices .add (si )
                except Exception :
                    continue 
        eprint (f"[INFO] found done sample_index: {len (done_indices )}")

    wf_mode ="a"if (args .resume and os .path .isfile (out_path ))else "w"
    out_handle =open (out_path if wf_mode =="a"else tmp_path ,wf_mode ,encoding ="utf-8")

    batch_records :List [Dict [str ,Any ]]=[]
    batch_imgs :List [Image .Image ]=[]
    batch_src :List [str ]=[]

    def flush_batch ():
        nonlocal batch_records ,batch_imgs ,batch_src 
        if not batch_records :
            return 
        outs =run_batch (model ,processor ,batch_imgs ,batch_src ,args .max_new_tokens )
        for rec ,pred in zip (batch_records ,outs ):
            rec ["local_hint_en"]=pred ["caption_en"]
            rec ["global_hint_en"]=", ".join (pred ["keywords_en"])
            out_handle .write (json .dumps (rec ,ensure_ascii =False )+"\n")
        out_handle .flush ()
        batch_records ,batch_imgs ,batch_src =[],[],[]

    n_total =0 
    n_skip =0 
    n_img_miss =0 

    with open (in_path ,"r",encoding ="utf-8")as rf :
        for line in tqdm (rf ,desc =f"VL-desc m30k {args .lang }-{args .split }"):
            line =line .strip ()
            if not line :
                continue 
            try :
                rec =json .loads (line )
            except Exception :
                continue 

            n_total +=1 
            si =rec .get ("sample_index",None )
            if args .resume and isinstance (si ,int )and si in done_indices :
                n_skip +=1 
                continue 

            img_path =resolve_image_path (images_root ,rec .get ("image_id"))
            if img_path is None :
                n_img_miss +=1 
                rec ["local_hint_en"]=""
                rec ["global_hint_en"]=""
                out_handle .write (json .dumps (rec ,ensure_ascii =False )+"\n")
                continue 

            try :
                img =Image .open (img_path ).convert ("RGB")
            except Exception :
                n_img_miss +=1 
                rec ["local_hint_en"]=""
                rec ["global_hint_en"]=""
                out_handle .write (json .dumps (rec ,ensure_ascii =False )+"\n")
                continue 

                # FULL IMAGE: direct use
            batch_records .append (rec )
            batch_imgs .append (img )
            batch_src .append (str (rec .get ("src_en","")))

            if len (batch_records )>=args .batch_size :
                flush_batch ()

    flush_batch ()
    out_handle .close ()

    if wf_mode =="w":
        os .replace (tmp_path ,out_path )

    eprint (f"[OK] wrote: {out_path }")
    eprint (f"[STAT] total={n_total } skip={n_skip } img_miss={n_img_miss }")


if __name__ =="__main__":
    main ()
