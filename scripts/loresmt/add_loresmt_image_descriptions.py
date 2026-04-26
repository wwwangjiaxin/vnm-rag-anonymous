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


LANG2CFG ={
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


def eprint (*args ,**kwargs ):
    print (*args ,**kwargs ,flush =True )


def resolve_input_path (data_root :str ,lang :str ,split :str )->str :
    cfg =LANG2CFG [lang ]
    base_dir =os .path .join (data_root ,cfg ["subdir"])
    candidates =[
    os .path .join (base_dir ,f"{cfg ['prefix']}_{split }.jsonl"),
    os .path .join (base_dir ,f"kb_{cfg ['prefix']}_{split }.jsonl"),
    ]
    for p in candidates :
        if os .path .isfile (p ):
            return p 
    raise FileNotFoundError (f"Cannot find input jsonl for lang={lang } split={split } under {base_dir }")


def resolve_output_path (out_root :str ,lang :str ,split :str )->str :
    os .makedirs (os .path .join (out_root ,lang ),exist_ok =True )
    return os .path .join (out_root ,lang ,f"{split }.qwen3vl_desc.jsonl")


def resolve_image_path (rec :Dict [str ,Any ],input_json_path :str ,images_root :str ="")->Optional [str ]:
# 1) absolute image path
    img =rec .get ("image",None )
    if isinstance (img ,str )and img and os .path .isfile (img ):
        return img 

        # 2) relative image path w.r.t. input json directory
    img_rel =rec .get ("image_rel",None )
    if isinstance (img_rel ,str )and img_rel :
        cand =os .path .join (os .path .dirname (input_json_path ),img_rel )
        if os .path .isfile (cand ):
            return cand 

            # 3) explicit image_name under provided images_root
    img_name =rec .get ("image_name",None )
    if images_root and isinstance (img_name ,str )and img_name :
        cand =os .path .join (images_root ,img_name )
        if os .path .isfile (cand ):
            return cand 

            # 4) image_index fallback
    img_idx =rec .get ("image_index",None )
    if images_root and img_idx is not None :
        for ext in [".png",".jpg",".jpeg",".webp"]:
            cand =os .path .join (images_root ,f"image_{img_idx }{ext }")
            if os .path .isfile (cand ):
                return cand 

    return None 


def extract_json_obj (text :str )->Optional [Dict [str ,Any ]]:
    t =text .strip ()
    t =re .sub (r"^```(?:json)?","",t ).strip ()
    t =re .sub (r"```$","",t ).strip ()

    try :
        obj =json .loads (t )
        if isinstance (obj ,dict ):
            return obj 
    except Exception :
        pass 

    m =re .search (r"\{.*\}",t ,flags =re .DOTALL )
    if not m :
        return None 
    cand =m .group (0 )
    try :
        obj =json .loads (cand )
        if isinstance (obj ,dict ):
            return obj 
    except Exception :
        return None 
    return None 


def clean_text (s :str )->str :
    s =s .replace ("\r"," ").replace ("\n"," ").strip ()
    s =re .sub (r"\s+"," ",s )
    return s 


@torch .inference_mode ()
def run_batch (model ,processor ,batch_imgs :List [Image .Image ],batch_src :List [str ],max_new_tokens :int ):
    """
    Returns list of dicts:
      {"caption_en": str, "keywords_en": list[str]}
    """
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
    ap .add_argument ("--lang",required =True ,choices =["ha","kr","ti"])
    ap .add_argument ("--split",required =True ,choices =["train","test"])
    ap .add_argument ("--model_path",required =True ,help ="path to vision_language_model")
    ap .add_argument ("--data_root",default =None )
    ap .add_argument ("--root",default =None )
    ap .add_argument ("--images_root",default ="",help ="optional override images root")
    ap .add_argument ("--out_root",default =None )
    ap .add_argument ("--batch_size",type =int ,default =4 )
    ap .add_argument ("--max_new_tokens",type =int ,default =96 )
    ap .add_argument ("--resume",action ="store_true")
    args =ap .parse_args ()
    if args .data_root is None :
        args .data_root =args .root 
    if args .out_root is None :
        args .out_root =os .path .join (args .data_root ,"vl_desc_full")

    in_path =resolve_input_path (args .data_root ,args .lang ,args .split )
    out_path =resolve_output_path (args .out_root ,args .lang ,args .split )
    tmp_path =out_path +".tmp"

    eprint (f"[INFO] input:  {in_path }")
    eprint (f"[INFO] output: {out_path }")
    eprint (f"[INFO] model:  {args .model_path }")

    try :
        from transformers import AutoProcessor 
        from transformers import Qwen3VLForConditionalGeneration # type: ignore
    except Exception as ex :
        raise RuntimeError (
        "Your transformers version does NOT support Qwen3-VL.\n"
        "Please install a version with Qwen3VLForConditionalGeneration.\n"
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

    done_keys =set ()
    if args .resume and os .path .isfile (out_path ):
        eprint (f"[INFO] resume from existing output: {out_path }")
        with open (out_path ,"r",encoding ="utf-8")as rf :
            for line in rf :
                line =line .strip ()
                if not line :
                    continue 
                try :
                    obj =json .loads (line )
                    key =obj .get ("sample_index",obj .get ("id",None ))
                    if key is not None :
                        done_keys .add (int (key ))
                except Exception :
                    continue 
        eprint (f"[INFO] found done samples: {len (done_keys )}")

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
            rec_out =dict (rec )

            # compatibility aliases
            if "src_en"not in rec_out :
                rec_out ["src_en"]=rec_out .get ("source","")
            if "tgt"not in rec_out :
                rec_out ["tgt"]=rec_out .get ("target","")
            if "sample_index"not in rec_out :
                rec_out ["sample_index"]=rec_out .get ("id",None )

            rec_out ["local_hint_en"]=pred ["caption_en"]
            rec_out ["global_hint_en"]=", ".join (pred ["keywords_en"])

            out_handle .write (json .dumps (rec_out ,ensure_ascii =False )+"\n")
        out_handle .flush ()
        batch_records ,batch_imgs ,batch_src =[],[],[]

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
            key =rec .get ("sample_index",rec .get ("id",None ))
            if args .resume and key is not None :
                try :
                    if int (key )in done_keys :
                        n_skip +=1 
                        continue 
                except Exception :
                    pass 

            img_path =resolve_image_path (rec ,in_path ,args .images_root )
            if img_path is None :
                n_img_miss +=1 
                rec_out =dict (rec )
                if "src_en"not in rec_out :
                    rec_out ["src_en"]=rec_out .get ("source","")
                if "tgt"not in rec_out :
                    rec_out ["tgt"]=rec_out .get ("target","")
                if "sample_index"not in rec_out :
                    rec_out ["sample_index"]=rec_out .get ("id",None )
                rec_out ["local_hint_en"]=""
                rec_out ["global_hint_en"]=""
                out_handle .write (json .dumps (rec_out ,ensure_ascii =False )+"\n")
                continue 

            try :
                img =Image .open (img_path ).convert ("RGB")
            except Exception :
                n_img_miss +=1 
                rec_out =dict (rec )
                if "src_en"not in rec_out :
                    rec_out ["src_en"]=rec_out .get ("source","")
                if "tgt"not in rec_out :
                    rec_out ["tgt"]=rec_out .get ("target","")
                if "sample_index"not in rec_out :
                    rec_out ["sample_index"]=rec_out .get ("id",None )
                rec_out ["local_hint_en"]=""
                rec_out ["global_hint_en"]=""
                out_handle .write (json .dumps (rec_out ,ensure_ascii =False )+"\n")
                continue 

            batch_records .append (rec )
            batch_imgs .append (img )
            batch_src .append (str (rec .get ("src_en",rec .get ("source",""))))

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