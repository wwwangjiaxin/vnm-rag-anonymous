#!/usr/bin/env python
# -*- coding: utf-8 -*-

'VNM-RAG utility script.'

import os 
import json 
import argparse 
from typing import List ,Dict ,Any 

import torch 
from tqdm import tqdm 
from PIL import Image 
from transformers import CLIPModel ,CLIPProcessor 


def _safe_int (x )->int :
    try :
        return int (round (float (x )))
    except Exception :
        return int (x )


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
            batch_bboxes =bboxes [i :i +batch_size ]# Implementation note.
            images =[]
            for p in batch_paths :
                img =Image .open (p ).convert ("RGB")
                # Implementation note.
                images .append (img )

            inputs =processor (
            images =images ,
            return_tensors ="pt"
            ).to (device )
            feats =model .get_image_features (**inputs )# (B, D)
            feats =feats /feats .norm (dim =-1 ,keepdim =True )
            all_embs .append (feats .cpu ())
    return torch .cat (all_embs ,dim =0 )


def iter_jsonl (path :str ):
    with open (path ,"r",encoding ="utf-8")as f :
        for line in f :
            line =line .strip ()
            if not line :
                continue 
            yield json .loads (line )


def main ():
    parser =argparse .ArgumentParser ()
    parser .add_argument ("--data_root",type =str ,required =True ,
    help ='VNM-RAG utility script.')
    parser .add_argument ("--lang",type =str ,required =True ,
    choices =["de","fr","cs"])
    parser .add_argument ("--split",type =str ,default ="train",
    help ='VNM-RAG utility script.')
    parser .add_argument ("--clip_path",type =str ,required =True ,
    help ='VNM-RAG utility script.')
    parser .add_argument ("--batch_size",type =int ,default =128 )
    parser .add_argument ("--device",type =str ,default ="cuda:0")

    # Implementation note.
    parser .add_argument ("--kb_dir_name",type =str ,default ="kb_multi30k_task1",
    help ='VNM-RAG utility script.')
    parser .add_argument ("--images_dir_name",type =str ,default ="images_multi30k",
    help ='VNM-RAG utility script.')
    parser .add_argument ("--index_dir_name",type =str ,default ="index_clip_full_m30k_task1",
    help ='VNM-RAG utility script.')

    args =parser .parse_args ()

    data_root =args .data_root 
    lang =args .lang 
    split =args .split 

    input_jsonl =os .path .join (
    data_root ,args .kb_dir_name ,lang ,f"{lang }_m30k_task1_{split }.jsonl"
    )
    images_root =os .path .join (data_root ,args .images_dir_name )
    index_dir =os .path .join (data_root ,args .index_dir_name ,lang )
    os .makedirs (index_dir ,exist_ok =True )

    print (f"[INFO] Reading JSONL: {input_jsonl }")
    print (f"[INFO] Image directory: {images_root }")
    print (f"[INFO] Output index: {index_dir }")

    metas :List [Dict [str ,Any ]]=[]
    texts :List [str ]=[]
    img_paths :List [str ]=[]
    img_bboxes :List [Dict [str ,int ]]=[]

    for idx ,obj in tqdm (enumerate (iter_jsonl (input_jsonl )),desc =f"collect metas ({lang }/{split })"):
        image_id =_safe_int (obj ["image_id"])
        en_text =str (obj ["src_en"])
        tgt_text =str (obj ["tgt"])
        image_path =os .path .join (images_root ,f"{image_id }.jpg")

        # Implementation note.
        bbox ={"x":0 ,"y":0 ,"w":1 ,"h":1 }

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
