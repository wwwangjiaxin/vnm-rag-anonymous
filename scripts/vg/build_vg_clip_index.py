#!/usr/bin/env python
# -*- coding: utf-8 -*-

'VNM-RAG utility script.'

import os 
import json 
import argparse 
from typing import List ,Dict ,Any ,Optional ,Tuple 

import torch 
import pandas as pd 
from tqdm import tqdm 
from PIL import Image 

from transformers import CLIPModel ,CLIPProcessor 


LANG2PREFIX ={
"hi":"hindi",
"bn":"bengali",
"ha":"hausa",
"ma":"malayalam",
}


def _safe_int (x )->int :
    try :
        return int (round (float (x )))
    except Exception :
        return int (x )


def _parse_bbox_from_row (row :pd .Series )->Dict [str ,int ]:
    'VNM-RAG utility script.'
    cols =set (row .index .tolist ())

    # Implementation note.
    if "bbox"in cols and row ["bbox"]is not None and str (row ["bbox"]).strip ()!="":
        b =row ["bbox"]
        if isinstance (b ,dict ):
            x ,y ,w ,h =b ["x"],b ["y"],b ["w"],b ["h"]
            return {"x":_safe_int (x ),"y":_safe_int (y ),"w":_safe_int (w ),"h":_safe_int (h )}
        s =str (b ).strip ()
        # Implementation note.
        if s .startswith ("{")and "'"in s and '"'not in s :
            s =s .replace ("'",'"')
        try :
            obj =json .loads (s )
            return {"x":_safe_int (obj ["x"]),"y":_safe_int (obj ["y"]),"w":_safe_int (obj ["w"]),"h":_safe_int (obj ["h"])}
        except Exception :
            pass 

            # 2) x y w h
    if {"x","y","w","h"}.issubset (cols ):
        return {"x":_safe_int (row ["x"]),"y":_safe_int (row ["y"]),"w":_safe_int (row ["w"]),"h":_safe_int (row ["h"])}

        # 3) bbox_x bbox_y bbox_w bbox_h
    if {"bbox_x","bbox_y","bbox_w","bbox_h"}.issubset (cols ):
        return {"x":_safe_int (row ["bbox_x"]),"y":_safe_int (row ["bbox_y"]),"w":_safe_int (row ["bbox_w"]),"h":_safe_int (row ["bbox_h"])}

        # 4) x y width height
    if {"x","y","width","height"}.issubset (cols ):
        return {"x":_safe_int (row ["x"]),"y":_safe_int (row ["y"]),"w":_safe_int (row ["width"]),"h":_safe_int (row ["height"])}

    raise ValueError ('VNM-RAG utility script.')


def _crop_pil (img :Image .Image ,bbox :Dict [str ,int ])->Image .Image :
    W ,H =img .size 
    x =max (0 ,min (_safe_int (bbox ["x"]),W -1 ))
    y =max (0 ,min (_safe_int (bbox ["y"]),H -1 ))
    w =max (1 ,_safe_int (bbox ["w"]))
    h =max (1 ,_safe_int (bbox ["h"]))
    x2 =max (x +1 ,min (x +w ,W ))
    y2 =max (y +1 ,min (y +h ,H ))
    return img .crop ((x ,y ,x2 ,y2 ))


def encode_texts_clip (
model :CLIPModel ,
processor :CLIPProcessor ,
texts :List [str ],
device :torch .device ,
batch_size :int =128 ,
)->torch .Tensor :
    'VNM-RAG utility script.'
    all_embs :List [torch .Tensor ]=[]
    model .eval ()
    with torch .no_grad ():
        for i in range (0 ,len (texts ),batch_size ):
            batch =texts [i :i +batch_size ]
            inputs =processor (
            text =batch ,
            return_tensors ="pt",
            padding =True ,
            truncation =True 
            ).to (device )
            feats =model .get_text_features (**inputs )# (B, D)
            feats =feats /feats .norm (dim =-1 ,keepdim =True )
            all_embs .append (feats .cpu ())
    return torch .cat (all_embs ,dim =0 )


def encode_images_clip_bbox (
model :CLIPModel ,
processor :CLIPProcessor ,
image_paths :List [str ],
bboxes :List [Dict [str ,int ]],
device :torch .device ,
batch_size :int =64 ,
)->torch .Tensor :
    'VNM-RAG utility script.'
    assert len (image_paths )==len (bboxes ),'VNM-RAG utility script.'
    all_embs :List [torch .Tensor ]=[]
    model .eval ()
    with torch .no_grad ():
        for i in range (0 ,len (image_paths ),batch_size ):
            batch_paths =image_paths [i :i +batch_size ]
            batch_bboxes =bboxes [i :i +batch_size ]
            images =[]
            for p ,bb in zip (batch_paths ,batch_bboxes ):
                img =Image .open (p ).convert ("RGB")
                # Implementation note.
                # Implementation note.
                # Implementation note.
                img =img 
                images .append (img )
            inputs =processor (
            images =images ,
            return_tensors ="pt"
            ).to (device )
            feats =model .get_image_features (**inputs )# (B, D)
            feats =feats /feats .norm (dim =-1 ,keepdim =True )
            all_embs .append (feats .cpu ())
    return torch .cat (all_embs ,dim =0 )


def main ():
    parser =argparse .ArgumentParser ()
    parser .add_argument ("--data_root",type =str ,required =True ,
    help ='VNM-RAG utility script.')
    parser .add_argument ("--lang",type =str ,required =True ,
    choices =["hi","bn","ha","ma"])
    parser .add_argument ("--clip_path",type =str ,required =True ,
    help ='VNM-RAG utility script.')
    parser .add_argument ("--batch_size",type =int ,default =128 )
    parser .add_argument ("--device",type =str ,default ="cuda:0")
    parser .add_argument ("--index_dir_name",type =str ,default ="index_clip",
    help ='VNM-RAG utility script.')
    args =parser .parse_args ()

    lang =args .lang 
    prefix =LANG2PREFIX [lang ]

    csv_path =os .path .join (
    args .data_root ,
    "raw",
    lang ,
    f"{prefix }-visual-genome-train.csv"
    )
    images_root =os .path .join (args .data_root ,"images")
    index_dir =os .path .join (args .data_root ,args .index_dir_name ,lang )
    os .makedirs (index_dir ,exist_ok =True )

    print (f"[INFO] Reading training set: {csv_path }")
    df =pd .read_csv (csv_path )
    import numpy as np 

    # Implementation note.
    for c in ["x","y","w","h","image_id"]:
        if c in df .columns :
            df [c ]=pd .to_numeric (df [c ],errors ="coerce")

            # Implementation note.
    need_cols =["image_id","x","y","w","h"]
    bad =df [need_cols ].isna ().any (axis =1 )
    if bad .any ():
        print (f"[WARN] Found invalid rows(non-numeric bbox or image_id): {bad .sum ()} / {len (df )}; they will be skipped")
        df =df [~bad ].reset_index (drop =True )

    if "image_id"not in df .columns or "english"not in df .columns :
        raise ValueError ('VNM-RAG utility script.')

        # Implementation note.
    if lang =="hi"and "hindi"in df .columns :
        tgt_col ="hindi"
    elif lang =="bn"and "bengali"in df .columns :
        tgt_col ="bengali"
    elif lang =="ha"and "hausa"in df .columns :
        tgt_col ="hausa"
    elif lang =="ma"and "malayalam"in df .columns :
        tgt_col ="malayalam"
    else :
        raise ValueError (f"{csv_path } Cannot find {lang } target column; check column names")

    metas :List [Dict [str ,Any ]]=[]
    texts :List [str ]=[]
    img_paths :List [str ]=[]
    img_bboxes :List [Dict [str ,int ]]=[]

    for idx ,row in tqdm (df .iterrows (),total =len (df ),desc =f"collect metas ({lang })"):
        image_id =int (row ["image_id"])
        en_text =str (row ["english"])
        tgt_text =str (row [tgt_col ])
        image_path =os .path .join (images_root ,f"{image_id }.jpg")

        bbox =_parse_bbox_from_row (row )# Implementation note.

        meta ={
        "kb_id":f"{lang }_train_{image_id :07d}_{idx :05d}",
        "lang":lang ,
        "image_id":image_id ,
        "image_path":image_path ,
        "en_text":en_text ,
        "tgt_train":tgt_text ,
        }
        metas .append (meta )
        texts .append (en_text )
        img_paths .append (image_path )
        img_bboxes .append (bbox )

    device =torch .device (args .device )

    print (f"[INFO] Loading CLIP model: {args .clip_path }")
    model =CLIPModel .from_pretrained (args .clip_path ).to (device )
    processor =CLIPProcessor .from_pretrained (args .clip_path )

    print ('VNM-RAG utility script.')
    text_embs =encode_texts_clip (
    model ,processor ,texts ,
    device =device ,batch_size =args .batch_size 
    )
    print (f"[INFO] Text embeddings shape: {text_embs .shape }")

    print ('VNM-RAG utility script.')
    img_embs =encode_images_clip_bbox (
    model ,processor ,img_paths ,img_bboxes ,
    device =device ,batch_size =64 
    )
    print (f"[INFO] Image embeddings shape: {img_embs .shape }")

    # Implementation note.
    meta_path =os .path .join (index_dir ,"train_meta.jsonl")
    text_path =os .path .join (index_dir ,"train_text.pt")
    img_path =os .path .join (index_dir ,"train_img.pt")

    print (f"[INFO] Writing meta -> {meta_path }")
    with open (meta_path ,"w",encoding ="utf-8")as f :
        for m in metas :
            f .write (json .dumps (m ,ensure_ascii =False )+"\n")

    print (f"[INFO] Text embeddings -> {text_path }")
    torch .save (text_embs ,text_path )

    print (f"[INFO] Image embeddings -> {img_path }")
    torch .save (img_embs ,img_path )

    print ('VNM-RAG utility script.')


if __name__ =="__main__":
    main ()
