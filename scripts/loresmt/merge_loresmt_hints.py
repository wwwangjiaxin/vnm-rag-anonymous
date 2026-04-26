#!/usr/bin/env python
# -*- coding: utf-8 -*-

'VNM-RAG utility script.'

import os 
import json 
import argparse 
from typing import Dict ,Any ,Optional ,Tuple 


def read_jsonl (path :str ):
    with open (path ,"r",encoding ="utf-8")as f :
        for line in f :
            line =line .strip ()
            if not line :
                continue 
            yield json .loads (line )


def write_jsonl (path :str ,rows ):
    os .makedirs (os .path .dirname (path ),exist_ok =True )
    with open (path ,"w",encoding ="utf-8")as f :
        for obj in rows :
            f .write (json .dumps (obj ,ensure_ascii =False )+"\n")


def key_sample_index (sample :Dict [str ,Any ])->Optional [int ]:
    if "sample_index"in sample :
        try :
            return int (sample ["sample_index"])
        except Exception :
            return None 
    if "id"in sample :
        try :
            return int (sample ["id"])
        except Exception :
            return None 
    return None 


def key_image_index (sample :Dict [str ,Any ])->Optional [int ]:
    if "image_index"in sample :
        try :
            return int (sample ["image_index"])
        except Exception :
            return None 
    if "image_id"in sample :
        try :
            return int (sample ["image_id"])
        except Exception :
            return None 
    return None 


def key_image_name (sample :Dict [str ,Any ])->Optional [str ]:
    x =sample .get ("image_name",None )
    if isinstance (x ,str )and x .strip ():
        return x .strip ()
    return None 


def index_by_sample_index (path :str )->Dict [int ,Dict [str ,Any ]]:
    idx ={}
    for obj in read_jsonl (path ):
        k =key_sample_index (obj )
        if k is not None :
            idx [k ]=obj 
    return idx 


def index_by_image_index (path :str )->Dict [int ,Dict [str ,Any ]]:
    idx ={}
    for obj in read_jsonl (path ):
        k =key_image_index (obj )
        if k is not None :
            idx [k ]=obj 
    return idx 


def index_by_image_name (path :str )->Dict [str ,Dict [str ,Any ]]:
    idx ={}
    for obj in read_jsonl (path ):
        k =key_image_name (obj )
        if k is not None :
            idx [k ]=obj 
    return idx 


def main ():
    ap =argparse .ArgumentParser ()
    ap .add_argument ("--lang",required =True ,help ="ha / kr / ti")
    ap .add_argument ("--split",required =True ,choices =["train","test"])

    ap .add_argument ("--kw_file",required =True ,help ="kw JSONL (has local_kw_hint_en / local_kw)")
    ap .add_argument ("--strong_file",required =True ,help ="strong JSONL (has prior.strong_hints etc.)")

    ap .add_argument (
    "--kw_field",
    default ="local_kw_hint_en",
    help ='VNM-RAG utility script.',
    )

    ap .add_argument (
    "--out_file",
    default ="",
    help ='VNM-RAG utility script.',
    )
    args =ap .parse_args ()

    lang =args .lang 
    split =args .split 

    if not args .out_file :
        args .out_file =f"/path/to/resource{lang }/{split }.kw_strong.jsonl"

    print (f"[INFO] lang={lang } split={split }")
    print (f"[INFO] kw_file     = {args .kw_file }")
    print (f"[INFO] strong_file = {args .strong_file }")
    print (f"[INFO] kw_field    = {args .kw_field }")
    print (f"[INFO] out_file    = {args .out_file }")

    # Implementation note.
    kw_by_idx =index_by_sample_index (args .kw_file )
    strong_by_idx =index_by_sample_index (args .strong_file )

    kw_by_img_idx =index_by_image_index (args .kw_file )
    strong_by_img_idx =index_by_image_index (args .strong_file )

    kw_by_img_name =index_by_image_name (args .kw_file )
    strong_by_img_name =index_by_image_name (args .strong_file )

    merged =[]

    miss_kw =0 
    miss_strong_hints =0 

    # Implementation note.
    for s in read_jsonl (args .strong_file ):
        out =dict (s )# Implementation note.

        # Implementation note.
        kw_obj =None 

        k_idx =key_sample_index (s )
        if k_idx is not None :
            kw_obj =kw_by_idx .get (k_idx )

        if kw_obj is None :
            k_img_idx =key_image_index (s )
            if k_img_idx is not None :
                kw_obj =kw_by_img_idx .get (k_img_idx )

        if kw_obj is None :
            k_img_name =key_image_name (s )
            if k_img_name is not None :
                kw_obj =kw_by_img_name .get (k_img_name )

        if kw_obj is None :
            miss_kw +=1 
        else :
        # Implementation note.
            if args .kw_field in kw_obj and (args .kw_field not in out or not out .get (args .kw_field )):
                out [args .kw_field ]=kw_obj .get (args .kw_field ,"")

            if "local_kw"in kw_obj and ("local_kw"not in out or not out .get ("local_kw")):
                out ["local_kw"]=kw_obj .get ("local_kw",[])

                # Implementation note.
            if "local_hint_en"in kw_obj and ("local_hint_en"not in out or not out .get ("local_hint_en")):
                out ["local_hint_en"]=kw_obj .get ("local_hint_en","")

            if "global_hint_en"in kw_obj and ("global_hint_en"not in out or not out .get ("global_hint_en")):
                out ["global_hint_en"]=kw_obj .get ("global_hint_en","")

                # Implementation note.
        prior =out .get ("prior")or {}
        strong_hints =""
        if isinstance (prior ,dict ):
            strong_hints =str (prior .get ("strong_hints","")or "")
        if not strong_hints or "(none)"in strong_hints .lower ():
            miss_strong_hints +=1 

        merged .append (out )

    print (f"[STAT] total(strong_file) = {len (merged )}")
    print (f"[STAT] miss_kw_match       = {miss_kw }/{len (merged )}")
    print (f"[STAT] miss_strong_hints   = {miss_strong_hints }/{len (merged )} (empty or '(none)')")

    write_jsonl (args .out_file ,merged )
    print (f"[DONE] saved: {args .out_file }")


if __name__ =="__main__":
    main ()