#!/usr/bin/env python
# -*- coding: utf-8 -*-

'VNM-RAG utility script.'

import os 
import csv 
import json 
import argparse 


LANG_PREFIX ={
"bn":"bengali",
"hi":"hindi",
"ha":"hausa",
"ma":"malayalam",
}

# Implementation note.
TGT_COL ={
"bn":"bengali",
"hi":"hindi",
"ha":"hausa",
"ma":"malayalam",
}


def convert_vg_csv_to_jsonl (data_root :str ,lang :str ,split :str ):
    assert lang in LANG_PREFIX ,f"lang={lang } not in {{{', '.join (LANG_PREFIX .keys ())}}}"
    assert split in {"train","dev","test","challenge"}

    prefix =LANG_PREFIX [lang ]

    in_csv =os .path .join (
    data_root ,
    "raw",
    lang ,
    f"{prefix }-visual-genome-{split }.csv",
    )

    out_dir =os .path .join (data_root ,"kb",lang )
    os .makedirs (out_dir ,exist_ok =True )
    out_jsonl =os .path .join (out_dir ,f"{lang }_vg_{split }.jsonl")

    print (f"[INFO] Reading CSV: {in_csv }")
    print (f"[INFO] Writing JSONL: {out_jsonl }")

    count =0 
    tgt_col =TGT_COL [lang ]

    with open (in_csv ,"r",encoding ="utf-8")as f_in ,open (out_jsonl ,"w",encoding ="utf-8")as f_out :

        reader =csv .DictReader (f_in )
        for idx ,row in enumerate (reader ):
            try :
                image_id =int (row ["image_id"])
                x =int (row ["x"])
                y =int (row ["y"])
                w =int (row ["w"])
                h =int (row ["h"])
            except KeyError as e :
                raise KeyError (f"CSV columns missing: {e }; inspect the header")from e 

            en =row .get ("english","").strip ()
            tgt =row .get (tgt_col ,"").strip ()

            item ={
            "lang":lang ,
            "split":split ,
            "sample_index":idx ,
            "image_id":image_id ,
            "bbox":{"x":x ,"y":y ,"w":w ,"h":h },
            "src_en":en ,
            "tgt":tgt ,
            }
            f_out .write (json .dumps (item ,ensure_ascii =False )+"\n")
            count +=1 

    print (f"[INFO] Wrote {count } samples")


def main ():
    parser =argparse .ArgumentParser ()
    parser .add_argument (
    "--data_root",
    type =str ,
    required =True ,
    help ='VNM-RAG utility script.',
    )
    parser .add_argument ("--lang",type =str ,required =True ,choices =["bn","hi","ha","ma"])
    parser .add_argument ("--split",type =str ,required =True ,
    choices =["train","dev","test","challenge"])
    args =parser .parse_args ()

    convert_vg_csv_to_jsonl (args .data_root ,args .lang ,args .split )


if __name__ =="__main__":
    main ()
