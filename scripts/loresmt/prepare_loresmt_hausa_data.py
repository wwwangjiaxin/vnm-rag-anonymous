#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os 
import re 
import json 
import zipfile 
import argparse 
from pathlib import Path 


def read_lines (path :Path ):
    with path .open ("r",encoding ="utf-8")as f :
        return [line .rstrip ("\n")for line in f ]


def ensure_dir (path :Path ):
    path .mkdir (parents =True ,exist_ok =True )


def extract_zip (zip_path :Path ,extract_dir :Path ):
    ensure_dir (extract_dir )
    pngs =list (extract_dir .glob ("image_*.png"))
    if pngs :
        print (f"[Skip] Images already extracted: {extract_dir } ({len (pngs )} png files found)")
        return 

    print (f"[Extract] {zip_path } -> {extract_dir }")
    with zipfile .ZipFile (zip_path ,"r")as zf :
        zf .extractall (extract_dir )
    print ("[Done] Extraction finished.")


def collect_images (image_dir :Path ):
    pattern =re .compile (r"^image_(\d+)\.png$")
    id2path ={}
    for p in image_dir .glob ("*.png"):
        m =pattern .match (p .name )
        if m :
            idx =int (m .group (1 ))
            id2path [idx ]=p 
    return id2path 


def detect_index_mode (id2img ,n_text ):
    keys =sorted (id2img .keys ())
    key_set =set (keys )

    one_based_ok =all (i in key_set for i in range (1 ,n_text +1 ))
    zero_based_ok =all (i in key_set for i in range (0 ,n_text ))

    if one_based_ok and zero_based_ok :
    # Implementation note.
        return "one_based"
    if one_based_ok :
        return "one_based"
    if zero_based_ok :
        return "zero_based"

        # Implementation note.
    print (f"[Diag] min image idx = {min (keys )if keys else 'N/A'}")
    print (f"[Diag] max image idx = {max (keys )if keys else 'N/A'}")
    print (f"[Diag] first 20 idx = {keys [:20 ]}")
    print (f"[Diag] last 20 idx = {keys [-20 :]if len (keys )>=20 else keys }")

    missing_one_based =[i for i in range (1 ,n_text +1 )if i not in key_set ][:20 ]
    missing_zero_based =[i for i in range (0 ,n_text )if i not in key_set ][:20 ]

    raise ValueError (
    "Cannot determine image indexing mode.\n"
    f"Missing under 1-based assumption (first 20): {missing_one_based }\n"
    f"Missing under 0-based assumption (first 20): {missing_zero_based }"
    )


def write_jsonl (path :Path ,records ):
    with path .open ("w",encoding ="utf-8")as f :
        for r in records :
            f .write (json .dumps (r ,ensure_ascii =False )+"\n")


def write_ids (path :Path ,ids ):
    with path .open ("w",encoding ="utf-8")as f :
        for x in ids :
            f .write (str (x )+"\n")


def main ():
    parser =argparse .ArgumentParser ()
    parser .add_argument ("--raw_dir",type =str ,required =True ,
    help ="Directory containing Hausa_images.zip, eng_hau-ENG.txt, eng_hau-HAU.txt")
    parser .add_argument ("--out_dir",type =str ,required =True ,
    help ="Output directory for prepared dataset")
    parser .add_argument ("--train_size",type =int ,default =8000 )
    parser .add_argument ("--test_size",type =int ,default =400 )
    parser .add_argument ("--force_reextract",action ="store_true")
    args =parser .parse_args ()

    raw_dir =Path (args .raw_dir )
    out_dir =Path (args .out_dir )

    eng_path =raw_dir /"eng_hau-ENG.txt"
    hau_path =raw_dir /"eng_hau-HAU.txt"
    zip_path =raw_dir /"Hausa_images.zip"

    if not eng_path .exists ():
        raise FileNotFoundError (f"Missing file: {eng_path }")
    if not hau_path .exists ():
        raise FileNotFoundError (f"Missing file: {hau_path }")
    if not zip_path .exists ():
        raise FileNotFoundError (f"Missing file: {zip_path }")

    ensure_dir (out_dir )
    image_dir =out_dir /"images"

    if args .force_reextract and image_dir .exists ():
        for p in image_dir .glob ("*"):
            if p .is_file ():
                p .unlink ()

    extract_zip (zip_path ,image_dir )

    eng_lines =read_lines (eng_path )
    hau_lines =read_lines (hau_path )

    if len (eng_lines )!=len (hau_lines ):
        raise ValueError (f"Line count mismatch: ENG={len (eng_lines )} vs HAU={len (hau_lines )}")

    n =len (eng_lines )
    print (f"[Check] Parallel text lines: {n }")

    if args .train_size +args .test_size >n :
        raise ValueError (
        f"train_size + test_size > total lines: "
        f"{args .train_size } + {args .test_size } > {n }"
        )

    id2img =collect_images (image_dir )
    print (f"[Check] Found image files: {len (id2img )}")

    if len (id2img )<n :
        raise ValueError (f"Not enough image files: found {len (id2img )} but need at least {n }")

    index_mode =detect_index_mode (id2img ,n )
    print (f"[Check] Detected image index mode: {index_mode }")

    records =[]
    for text_idx in range (1 ,n +1 ):
        if index_mode =="one_based":
            img_idx =text_idx 
        elif index_mode =="zero_based":
            img_idx =text_idx -1 
        else :
            raise ValueError (f"Unknown index mode: {index_mode }")

        img_path =id2img [img_idx ]

        rec ={
        "id":text_idx ,
        "orig_index":text_idx ,
        "image_index":img_idx ,
        "src_lang":"en",
        "tgt_lang":"ha",
        "source":eng_lines [text_idx -1 ],
        "target":hau_lines [text_idx -1 ],
        "image":str (img_path .resolve ()),
        "image_rel":f"images/{img_path .name }",
        "image_name":img_path .name ,
        }
        records .append (rec )

        # contiguous split
    train_records =records [:args .train_size ]
    test_records =records [args .train_size :args .train_size +args .test_size ]

    all_jsonl =out_dir /"all_en_ha.jsonl"
    train_jsonl =out_dir /"kb_en_ha_train.jsonl"
    test_jsonl =out_dir /"en_ha_test.jsonl"
    train_ids =out_dir /"train_ids.txt"
    test_ids =out_dir /"test_ids.txt"
    meta_json =out_dir /"meta.json"

    write_jsonl (all_jsonl ,records )
    write_jsonl (train_jsonl ,train_records )
    write_jsonl (test_jsonl ,test_records )
    write_ids (train_ids ,[r ["id"]for r in train_records ])
    write_ids (test_ids ,[r ["id"]for r in test_records ])

    meta ={
    "dataset_name":"LoResMT-Hausa-Synthetic-MMT",
    "direction":"en->ha",
    "total":n ,
    "train_size":len (train_records ),
    "test_size":len (test_records ),
    "image_index_mode":index_mode ,
    "raw_dir":str (raw_dir .resolve ()),
    "out_dir":str (out_dir .resolve ()),
    "image_dir":str (image_dir .resolve ()),
    "files":{
    "all_jsonl":str (all_jsonl .resolve ()),
    "train_jsonl":str (train_jsonl .resolve ()),
    "test_jsonl":str (test_jsonl .resolve ()),
    "train_ids":str (train_ids .resolve ()),
    "test_ids":str (test_ids .resolve ()),
    }
    }
    with meta_json .open ("w",encoding ="utf-8")as f :
        json .dump (meta ,f ,ensure_ascii =False ,indent =2 )

    print ("\n[Done] Prepared dataset written to:")
    print (f"  - {all_jsonl }")
    print (f"  - {train_jsonl }")
    print (f"  - {test_jsonl }")
    print (f"  - {train_ids }")
    print (f"  - {test_ids }")
    print (f"  - {meta_json }")


if __name__ =="__main__":
    main ()