#!/usr/bin/env python
# -*- coding: utf-8 -*-

'VNM-RAG utility script.'

import re 
import json 
import gzip 
import argparse 
from pathlib import Path 
from typing import List 


def read_txt (path :Path )->List [str ]:
    with open (path ,"r",encoding ="utf-8",errors ="replace")as f :
        return [ln .strip ()for ln in f if ln .strip ()]


def read_gz (path :Path )->List [str ]:
    with gzip .open (path ,"rt",encoding ="utf-8",errors ="replace")as f :
        return [ln .rstrip ("\n")for ln in f ]


def parse_image_id (name :str )->int :
# Implementation note.
    base =name .strip ().split ("/")[-1 ].split ("\\")[-1 ]
    stem =base .rsplit (".",1 )[0 ]
    if stem .isdigit ():
        return int (stem )
    m =re .search (r"\d+",stem )
    if not m :
        raise ValueError (f"Cannot parse image_id from: {name }")
    return int (m .group (0 ))


def save_jsonl (path :Path ,rows :List [dict ])->None :
    path .parent .mkdir (parents =True ,exist_ok =True )
    with open (path ,"w",encoding ="utf-8")as f :
        for r in rows :
            f .write (json .dumps (r ,ensure_ascii =False )+"\n")


def main ():
    ap =argparse .ArgumentParser ()
    ap .add_argument ("--task1_root",type =str ,required =True ,
    help ='VNM-RAG utility script.')
    ap .add_argument ("--out_root",type =str ,required =True ,
    help ='VNM-RAG utility script.')
    ap .add_argument ("--tgt_langs",type =str ,default ="de,fr,cs",
    help ='VNM-RAG utility script.')
    ap .add_argument ("--splits",type =str ,
    default ="train,val,test_2016_flickr,test_2017_flickr,test_2018_flickr",
    help ='VNM-RAG utility script.')
    ap .add_argument ("--use_tok",action ="store_true",
    help ='VNM-RAG utility script.')
    ap .add_argument ("--out_prefix",type =str ,default ="m30k_task1",
    help ='VNM-RAG utility script.')
    args =ap .parse_args ()

    task1 =Path (args .task1_root )
    out_root =Path (args .out_root )

    img_split_dir =task1 /"image_splits"
    raw_dir =task1 /"raw"
    tok_dir =task1 /"tok"

    tgt_langs =[x .strip ()for x in args .tgt_langs .split (",")if x .strip ()]
    splits =[x .strip ()for x in args .splits .split (",")if x .strip ()]

    print ("[INFO] task1_root:",task1 )
    print ("[INFO] out_root  :",out_root )
    print ("[INFO] tgt_langs :",tgt_langs )
    print ("[INFO] splits    :",splits )
    print ("[INFO] use_tok   :",args .use_tok )

    for tgt in tgt_langs :
        for sp in splits :
            split_list =img_split_dir /f"{sp }.txt"
            if not split_list .exists ():
                print (f"[SKIP] {tgt }/{sp } missing split list: {split_list }")
                continue 

            image_names =read_txt (split_list )
            image_ids =[parse_image_id (x )for x in image_names ]

            if args .use_tok :
                src_path =tok_dir /f"{sp }.lc.norm.tok.en"
                tgt_path =tok_dir /f"{sp }.lc.norm.tok.{tgt }"
                if (not src_path .exists ())or (not tgt_path .exists ()):
                    print (f"[SKIP] {tgt }/{sp } missing tok files: {src_path } or {tgt_path }")
                    continue 
                src_lines =read_txt (src_path )
                tgt_lines =read_txt (tgt_path )
            else :
                src_path =raw_dir /f"{sp }.en.gz"
                tgt_path =raw_dir /f"{sp }.{tgt }.gz"
                if (not src_path .exists ())or (not tgt_path .exists ()):
                    print (f"[SKIP] {tgt }/{sp } missing raw files: {src_path } or {tgt_path }")
                    continue 
                src_lines =read_gz (src_path )
                tgt_lines =read_gz (tgt_path )

            if not (len (image_ids )==len (src_lines )==len (tgt_lines )):
                raise RuntimeError (
                f"Length mismatch for {tgt }/{sp }: "
                f"images={len (image_ids )} en={len (src_lines )} tgt={len (tgt_lines )}"
                )

            rows =[]
            for i ,(img_id ,en ,tg )in enumerate (zip (image_ids ,src_lines ,tgt_lines )):
                rows .append ({
                "lang":tgt ,
                "split":sp ,
                "sample_index":i ,
                "image_id":int (img_id ),
                "src_en":en ,
                "tgt":tg 
                })

            out_path =out_root /tgt /f"{tgt }_{args .out_prefix }_{sp }.jsonl"
            save_jsonl (out_path ,rows )
            print (f"[OK] {tgt }/{sp } -> {out_path } (N={len (rows )})")

    print ("[DONE] all jsonl generated.")


if __name__ =="__main__":
    main ()
