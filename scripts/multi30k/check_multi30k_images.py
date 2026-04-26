#!/usr/bin/env python
# -*- coding: utf-8 -*-

'VNM-RAG utility script.'

import argparse 
import json 
from pathlib import Path 
from typing import List ,Tuple 


EXTS =[".jpg",".jpeg",".png",".JPG",".JPEG",".PNG"]


def iter_jsonl (path :Path ):
    with open (path ,"r",encoding ="utf-8",errors ="replace")as f :
        for line_no ,line in enumerate (f ,1 ):
            line =line .strip ()
            if not line :
                continue 
            try :
                yield json .loads (line )
            except Exception as e :
                raise RuntimeError (f"Bad json at {path } line {line_no }: {e }")


def find_image_file (images_dir :Path ,image_id :int )->Tuple [bool ,str ]:
    stem =str (int (image_id ))
    for ext in EXTS :
        p =images_dir /f"{stem }{ext }"
        if p .exists ():
            return True ,p .name 
    return False ,f"{stem }.jpg"


def check_one (jsonl_path :Path ,images_dir :Path ,max_show :int =20 )->Tuple [int ,int ,List [str ]]:
    total =0 
    missing =0 
    miss_examples :List [str ]=[]

    for obj in iter_jsonl (jsonl_path ):
        total +=1 
        image_id =obj .get ("image_id",None )
        if image_id is None :
            missing +=1 
            if len (miss_examples )<max_show :
                miss_examples .append ("NO_image_id_field")
            continue 

        ok ,fname =find_image_file (images_dir ,int (image_id ))
        if not ok :
            missing +=1 
            if len (miss_examples )<max_show :
                miss_examples .append (fname )

    return total ,missing ,miss_examples 


def main ():
    ap =argparse .ArgumentParser ()
    ap .add_argument ("--kb_root",type =str ,required =True ,
    help ='VNM-RAG utility script.')
    ap .add_argument ("--images_dir",type =str ,required =True ,
    help ='VNM-RAG utility script.')
    ap .add_argument ("--langs",nargs ="+",default =["de","fr","cs"])
    ap .add_argument ("--splits",nargs ="+",default =["train","test_2016_flickr"])
    ap .add_argument ("--max_show",type =int ,default =4 )
    args =ap .parse_args ()

    kb_root =Path (args .kb_root )
    images_dir =Path (args .images_dir )

    print (f"[INFO] kb_root   = {kb_root }")
    print (f"[INFO] images_dir= {images_dir }")
    print (f"[INFO] langs     = {args .langs }")
    print (f"[INFO] splits    = {args .splits }")
    print ("")

    if not images_dir .exists ():
        raise FileNotFoundError (f"images_dir not found: {images_dir }")

    any_missing =False 

    for lang in args .langs :
        for sp in args .splits :
            jsonl =kb_root /lang /f"{lang }_m30k_task1_{sp }.jsonl"
            if not jsonl .exists ():
                print (f"[SKIP] missing jsonl: {jsonl }")
                continue 

            total ,miss ,examples =check_one (jsonl ,images_dir ,args .max_show )
            ratio =(miss /total *100.0 )if total >0 else 0.0 
            print (f"[CHECK] {lang }/{sp }: total={total }  missing={miss }  missing_rate={ratio :.2f}%")
            if miss >0 :
                any_missing =True 
                print ("  examples:",examples [:min (len (examples ),10 )])
            print ("")

    if any_missing :
        print ('VNM-RAG utility script.')
    else :
        print ("[OK] All images exist for the checked splits.")


if __name__ =="__main__":
    main ()
