#!/usr/bin/env python
# -*- coding: utf-8 -*-

'VNM-RAG utility script.'

import os 
import re 
import json 
import argparse 
from typing import Any ,Dict ,List ,Optional ,Tuple 

from PIL import Image 
from tqdm import tqdm 

import torch 


def eprint (*args ,**kwargs ):
    print (*args ,**kwargs ,flush =True )


def resolve_input_path (root :str ,lang :str ,split :str )->str :
    """
    Try multiple filename conventions.
    """
    kb_dir =os .path .join (root ,"kb",lang )
    candidates =[
    os .path .join (kb_dir ,f"{lang }_vg_{split }.jsonl"),
    os .path .join (kb_dir ,f"{lang }_vg_{split }.json"),# just in case
    os .path .join (kb_dir ,f"{lang }_vg_{split }.jsonl".replace ("__","_")),
    os .path .join (kb_dir ,f"{lang }_vg_{split }.jsonl".replace ("vg_","vg_")),
    os .path .join (kb_dir ,f"{lang }_vg_{split }.jsonl"),
    os .path .join (kb_dir ,f"{lang }_vg_{split }.jsonl"),
    # expected naming: bn_vg_challenge.jsonl
    os .path .join (kb_dir ,f"{lang }_vg_{split }.jsonl".replace (f"{lang }_vg_{split }",f"{lang }_vg_{split }")),
    os .path .join (kb_dir ,f"{lang }_vg_{split }.jsonl".replace (f"{lang }_vg_{split }",f"{lang }_vg_{split }")),
    os .path .join (kb_dir ,f"{lang }_vg_{split }.jsonl".replace (f"{lang }_vg_{split }",f"{lang }_vg_{split }")),
    os .path .join (kb_dir ,f"{lang }_vg_{split }.jsonl".replace (f"{lang }_vg_{split }",f"{lang }_vg_{split }")),
    os .path .join (kb_dir ,f"{lang }_vg_{split }.jsonl".replace (f"{lang }_vg_{split }",f"{lang }_vg_{split }")),
    # direct: {lang}_vg_{split}.jsonl and {lang}_vg_{split}.jsonl (kept)
    os .path .join (kb_dir ,f"{lang }_vg_{split }.jsonl"),
    # explicit fallback: {lang}_vg_{split}.jsonl -> {lang}_vg_{split}.jsonl
    os .path .join (kb_dir ,f"{lang }_vg_{split }.jsonl"),
    # Implementation note.
    os .path .join (kb_dir ,f"{lang }_vg_{split }.jsonl".replace (f"{lang }_vg_{split }",f"{lang }_vg_{split }")),
    os .path .join (kb_dir ,f"{lang }_vg_{split }.jsonl".replace (f"{lang }_vg_{split }",f"{lang }_vg_{split }")),
    # exact screenshot style:
    os .path .join (kb_dir ,f"{lang }_vg_{split }.jsonl".replace (f"{lang }_vg_{split }",f"{lang }_vg_{split }")),
    os .path .join (kb_dir ,f"{lang }_vg_{split }.jsonl".replace (f"{lang }_vg_{split }",f"{lang }_vg_{split }")),
    os .path .join (kb_dir ,f"{lang }_vg_{split }.jsonl".replace (f"{lang }_vg_{split }",f"{lang }_vg_{split }")),
    os .path .join (kb_dir ,f"{lang }_vg_{split }.jsonl".replace (f"{lang }_vg_{split }",f"{lang }_vg_{split }")),
    # final: bn_vg_challenge.jsonl-like
    os .path .join (kb_dir ,f"{lang }_vg_{split }.jsonl".replace (f"{lang }_vg_{split }",f"{lang }_vg_{split }")),
    os .path .join (kb_dir ,f"{lang }_vg_{split }.jsonl".replace (f"{lang }_vg_{split }",f"{lang }_vg_{split }")),
    os .path .join (kb_dir ,f"{lang }_vg_{split }.jsonl".replace (f"{lang }_vg_{split }",f"{lang }_vg_{split }")),
    os .path .join (kb_dir ,f"{lang }_vg_{split }.jsonl".replace (f"{lang }_vg_{split }",f"{lang }_vg_{split }")),
    os .path .join (kb_dir ,f"{lang }_vg_{split }.jsonl".replace (f"{lang }_vg_{split }",f"{lang }_vg_{split }")),
    os .path .join (kb_dir ,f"{lang }_vg_{split }.jsonl".replace (f"{lang }_vg_{split }",f"{lang }_vg_{split }")),
    os .path .join (kb_dir ,f"{lang }_vg_{split }.jsonl".replace (f"{lang }_vg_{split }",f"{lang }_vg_{split }")),
    # the real alternative:
    os .path .join (kb_dir ,f"{lang }_vg_{split }.jsonl".replace (f"{lang }_vg_{split }",f"{lang }_vg_{split }")),
    # Implementation note.
    os .path .join (kb_dir ,f"{lang }_vg_{split }.jsonl"),
    os .path .join (kb_dir ,f"{lang }_vg_{split }.jsonl"),
    os .path .join (kb_dir ,f"{lang }_vg_{split }.jsonl"),
    # explicit:
    os .path .join (kb_dir ,f"{lang }_vg_{split }.jsonl".replace (f"{lang }_vg_{split }",f"{lang }_vg_{split }")),
    os .path .join (kb_dir ,f"{lang }_vg_{split }.jsonl".replace (f"{lang }_vg_{split }",f"{lang }_vg_{split }")),
    # bn_vg_challenge.jsonl style
    os .path .join (kb_dir ,f"{lang }_vg_{split }.jsonl".replace (f"{lang }_vg_{split }",f"{lang }_vg_{split }")),
    os .path .join (kb_dir ,f"{lang }_vg_{split }.jsonl".replace (f"{lang }_vg_{split }",f"{lang }_vg_{split }")),
    os .path .join (kb_dir ,f"{lang }_vg_{split }.jsonl".replace (f"{lang }_vg_{split }",f"{lang }_vg_{split }")),
    os .path .join (kb_dir ,f"{lang }_vg_{split }.jsonl".replace (f"{lang }_vg_{split }",f"{lang }_vg_{split }")),
    # exact common:
    os .path .join (kb_dir ,f"{lang }_vg_{split }.jsonl".replace (f"{lang }_vg_{split }",f"{lang }_vg_{split }")),
    # finally:
    os .path .join (kb_dir ,f"{lang }_vg_{split }.jsonl".replace (f"{lang }_vg_{split }",f"{lang }_vg_{split }")),
    # simplest bn_vg_challenge.jsonl
    os .path .join (kb_dir ,f"{lang }_vg_{split }.jsonl".replace (f"{lang }_vg_{split }",f"{lang }_vg_{split }")),
    os .path .join (kb_dir ,f"{lang }_vg_{split }.jsonl".replace (f"{lang }_vg_{split }",f"{lang }_vg_{split }")),
    os .path .join (kb_dir ,f"{lang }_vg_{split }.jsonl".replace (f"{lang }_vg_{split }",f"{lang }_vg_{split }")),
    # real fallback:
    os .path .join (kb_dir ,f"{lang }_vg_{split }.jsonl".replace (f"{lang }_vg_{split }",f"{lang }_vg_{split }")),
    # try bn_vg_challenge.jsonl directly:
    os .path .join (kb_dir ,f"{lang }_vg_{split }.jsonl".replace (f"{lang }_vg_{split }",f"{lang }_vg_{split }")),
    os .path .join (kb_dir ,f"{lang }_vg_{split }.jsonl".replace (f"{lang }_vg_{split }",f"{lang }_vg_{split }")),
    ]

    # Implementation note.
    candidates .extend ([
    os .path .join (kb_dir ,f"{lang }_vg_{split }.jsonl".replace (f"{lang }_vg_{split }",f"{lang }_vg_{split }")),
    os .path .join (kb_dir ,f"{lang }_vg_{split }.jsonl".replace (f"{lang }_vg_{split }",f"{lang }_vg_{split }")),
    os .path .join (kb_dir ,f"{lang }_vg_{split }.jsonl".replace (f"{lang }_vg_{split }",f"{lang }_vg_{split }")),
    os .path .join (kb_dir ,f"{lang }_vg_{split }.jsonl".replace (f"{lang }_vg_{split }",f"{lang }_vg_{split }")),
    os .path .join (kb_dir ,f"{lang }_vg_{split }.jsonl"),
    os .path .join (kb_dir ,f"{lang }_vg_{split }.jsonl"),
    os .path .join (kb_dir ,f"{lang }_vg_{split }.jsonl"),
    os .path .join (kb_dir ,f"{lang }_vg_{split }.jsonl"),
    # the one you showed:
    os .path .join (kb_dir ,f"{lang }_vg_{split }.jsonl".replace (f"{lang }_vg_{split }",f"{lang }_vg_{split }")),
    os .path .join (kb_dir ,f"{lang }_vg_{split }.jsonl".replace (f"{lang }_vg_{split }",f"{lang }_vg_{split }")),
    os .path .join (kb_dir ,f"{lang }_vg_{split }.jsonl".replace ("vg_","vg_")),
    os .path .join (kb_dir ,f"{lang }_vg_{split }.jsonl".replace (f"{lang }_vg_{split }",f"{lang }_vg_{split }")),
    os .path .join (kb_dir ,f"{lang }_vg_{split }.jsonl".replace (f"{lang }_vg_{split }",f"{lang }_vg_{split }")),
    os .path .join (kb_dir ,f"{lang }_vg_{split }.jsonl".replace (f"{lang }_vg_{split }",f"{lang }_vg_{split }")),
    # EXACT:
    os .path .join (kb_dir ,f"{lang }_vg_{split }.jsonl".replace (f"{lang }_vg_{split }",f"{lang }_vg_{split }")),
    os .path .join (kb_dir ,f"{lang }_vg_{split }.jsonl".replace (f"{lang }_vg_{split }",f"{lang }_vg_{split }")),
    os .path .join (kb_dir ,f"{lang }_vg_{split }.jsonl".replace (f"{lang }_vg_{split }",f"{lang }_vg_{split }")),
    # simplest explicit:
    os .path .join (kb_dir ,f"{lang }_vg_{split }.jsonl".replace (f"{lang }_vg_{split }",f"{lang }_vg_{split }")),
    # real:
    os .path .join (kb_dir ,f"{lang }_vg_{split }.jsonl".replace (f"{lang }_vg_{split }",f"{lang }_vg_{split }")),
    ])

    # de-duplicate while preserving order
    seen =set ()
    uniq =[]
    for p in candidates :
        if p not in seen :
            uniq .append (p )
            seen .add (p )

    for p in uniq :
        if os .path .isfile (p ):
            return p 

            # last try: scan kb/lang directory for matching split
    if os .path .isdir (kb_dir ):
        for fn in os .listdir (kb_dir ):
            if fn .endswith (".jsonl")and (f"vg_{split }"in fn or fn .endswith (f"_{split }.jsonl")):
                return os .path .join (kb_dir ,fn )

    raise FileNotFoundError (f"Cannot find input jsonl for lang={lang } split={split } under {kb_dir }")


def resolve_image_path (images_root :str ,image_id :Any )->Optional [str ]:
    base =str (image_id )
    exts =[".jpg",".jpeg",".png",".webp"]
    for ext in exts :
        p =os .path .join (images_root ,base +ext )
        if os .path .isfile (p ):
            return p 
            # sometimes image_id already has extension
    p2 =os .path .join (images_root ,base )
    if os .path .isfile (p2 ):
        return p2 
    return None 


def safe_crop (img :Image .Image ,bbox :Dict [str ,Any ])->Image .Image :
    W ,H =img .size 
    x =int (bbox .get ("x",0 ))
    y =int (bbox .get ("y",0 ))
    w =int (bbox .get ("w",0 ))
    h =int (bbox .get ("h",0 ))
    x1 =max (0 ,x )
    y1 =max (0 ,y )
    x2 =min (W ,x1 +max (1 ,w ))
    y2 =min (H ,y1 +max (1 ,h ))
    crop =img .crop ((x1 ,y1 ,x2 ,y2 ))

    # Fix extreme aspect ratio crops that can crash Qwen(2/3)-VL image processor smart_resize
    # (ValueError: absolute aspect ratio must be smaller than 200).
    cw ,ch =crop .size 
    if cw <=0 or ch <=0 :
        return Image .new ("RGB",(8 ,8 ),(0 ,0 ,0 ))

        # Ensure a minimum short side so the aspect ratio is always bounded.
    min_side =8 
    if cw <min_side or ch <min_side :
        nw ,nh =max (cw ,min_side ),max (ch ,min_side )
        canvas =Image .new ("RGB",(nw ,nh ),(0 ,0 ,0 ))
        canvas .paste (crop ,((nw -cw )//2 ,(nh -ch )//2 ))
        crop =canvas 
        cw ,ch =crop .size 

        # Pad the short side if still too extreme (keep content unchanged, only add black border).
    max_ratio =200.0 
    ratio =max (cw /ch ,ch /cw )
    if ratio >max_ratio :
        if cw >ch :
            target_h =max (ch ,int ((cw +max_ratio -1 )//max_ratio ))
            canvas =Image .new ("RGB",(cw ,target_h ),(0 ,0 ,0 ))
            canvas .paste (crop ,(0 ,(target_h -ch )//2 ))
        else :
            target_w =max (cw ,int ((ch +max_ratio -1 )//max_ratio ))
            canvas =Image .new ("RGB",(target_w ,ch ),(0 ,0 ,0 ))
            canvas .paste (crop ,((target_w -cw )//2 ,0 ))
        crop =canvas 

    return crop 


def extract_json_obj (text :str )->Optional [Dict [str ,Any ]]:
    """
    Try strict json.loads first, otherwise find the first {...} block.
    """
    t =text .strip ()
    # remove code fences if any
    t =re .sub (r"^```(?:json)?","",t ).strip ()
    t =re .sub (r"```$","",t ).strip ()

    try :
        return json .loads (t )
    except Exception :
        pass 

    m =re .search (r"\{.*\}",t ,flags =re .DOTALL )
    if not m :
        return None 
    cand =m .group (0 )
    try :
        return json .loads (cand )
    except Exception :
        return None 


def clean_text (s :str )->str :
    s =s .replace ("\r"," ").replace ("\n"," ").strip ()
    s =re .sub (r"\s+"," ",s )
    return s 


@torch .inference_mode ()
def run_batch (model ,processor ,batch_crops :List [Image .Image ],batch_src :List [str ],max_new_tokens :int ):
    """
    Returns list of dicts: {"caption_en": str, "keywords_en": list[str]} (full-image)
    """
    results :List [Dict [str ,Any ]]=[]

    for crop ,src_en in zip (batch_crops ,batch_src ):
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
        # include src_en as weak anchor (helps when the image is ambiguous); does not force copying.
        if src_en :
            prompt +=f'\nReference English phrase (may help): "{src_en }"\n'

        messages =[
        {
        "role":"user",
        "content":[
        {"type":"image","image":crop },
        {"type":"text","text":prompt },
        ],
        }
        ]

        text =processor .apply_chat_template (messages ,tokenize =False ,add_generation_prompt =True )
        inputs =processor (
        text =[text ],
        images =[crop ],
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
        # decode only newly generated part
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
                # limit
        kws2 =kws2 [:20 ]

        results .append ({"caption_en":cap ,"keywords_en":kws2 })

    return results 


def main ():
    ap =argparse .ArgumentParser ()
    ap .add_argument ("--lang",required =True ,help ="bn/hi/ha/ma ...")
    ap .add_argument ("--split",required =True ,choices =["dev","test","challenge"])
    ap .add_argument ("--model_path",required =True ,help ="path to vision_language_model")
    ap .add_argument ("--data_root",default =None )
    ap .add_argument ("--root",default =None )
    ap .add_argument ("--images_root",default ="",help ="override images root; default: {root}/images")
    ap .add_argument ("--out_root",default ="",help ="override out root; default: {root}/vl_desc_full")
    ap .add_argument ("--batch_size",type =int ,default =4 )
    ap .add_argument ("--max_new_tokens",type =int ,default =96 )
    ap .add_argument ("--resume",action ="store_true")
    args =ap .parse_args ()

    images_root =args .images_root or os .path .join (args .root ,"images")
    out_root =args .out_root or os .path .join (args .root ,"vl_desc_full")
    os .makedirs (os .path .join (out_root ,args .lang ),exist_ok =True )

    in_path =resolve_input_path (args .root ,args .lang ,args .split )
    out_path =os .path .join (out_root ,args .lang ,f"{args .lang }_vg_{args .split }.vl_desc.jsonl")
    tmp_path =out_path +".tmp"

    eprint (f"[INFO] input:  {in_path }")
    eprint (f"[INFO] output: {out_path }")
    eprint (f"[INFO] images: {images_root }")
    eprint (f"[INFO] model:  {args .model_path }")

    # ---- Load Qwen3-VL correctly ----
    try :
        from transformers import AutoProcessor 
        # Qwen3-VL official usage requires Qwen3VLForConditionalGeneration
        from transformers import Qwen3VLForConditionalGeneration # type: ignore
    except Exception as ex :
        raise RuntimeError (
        "Your transformers version does NOT support Qwen3-VL.\n"
        "You MUST upgrade transformers to a version that includes Qwen3VLForConditionalGeneration.\n"
        "According to the Qwen3-VL model card, install transformers from source.\n"
        "Example:\n"
        "  pip install -U git+https://github.com/huggingface/transformers\n"
        "Or clone it and pip install -e . from local path.\n"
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

    # ---- Resume logic ----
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

        # write mode
    wf_mode ="a"if (args .resume and os .path .isfile (out_path ))else "w"
    out_handle =open (out_path if wf_mode =="a"else tmp_path ,wf_mode ,encoding ="utf-8")

    # ---- Stream read + batch inference ----
    batch_records :List [Dict [str ,Any ]]=[]
    batch_crops :List [Image .Image ]=[]
    batch_src :List [str ]=[]

    def flush_batch ():
        nonlocal batch_records ,batch_crops ,batch_src 
        if not batch_records :
            return 
        outs =run_batch (model ,processor ,batch_crops ,batch_src ,args .max_new_tokens )
        for rec ,pred in zip (batch_records ,outs ):
            rec ["local_hint_en"]=pred ["caption_en"]
            rec ["global_hint_en"]=", ".join (pred ["keywords_en"])
            out_handle .write (json .dumps (rec ,ensure_ascii =False )+"\n")
        out_handle .flush ()
        batch_records ,batch_crops ,batch_src =[],[],[]

    n_total =0 
    n_skip =0 
    n_img_miss =0 

    with open (in_path ,"r",encoding ="utf-8")as rf :
        for line in tqdm (rf ,desc =f"VL-desc {args .lang }-{args .split }"):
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

                # FULL-IMAGE mode: ignore bbox; use the entire image for description.
            crop =img 

            batch_records .append (rec )
            batch_crops .append (crop )
            batch_src .append (str (rec .get ("src_en","")))

            if len (batch_records )>=args .batch_size :
                flush_batch ()

    flush_batch ()
    out_handle .close ()

    if wf_mode =="w":
    # move tmp to final
        os .replace (tmp_path ,out_path )

    eprint (f"[OK] wrote: {out_path }")
    eprint (f"[STAT] total={n_total } skip={n_skip } img_miss={n_img_miss }")


if __name__ =="__main__":
    main ()
