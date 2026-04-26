#!/usr/bin/env python3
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


LANG2DATA ={
"ha":{
"train_jsonl":"hausa_en2ha/kb_en_ha_train.jsonl",
"tgt_lang":"ha",
"name":"hausa",
},
"kr":{
"train_jsonl":"kanuri_en2kr/kb_en_kr_train.jsonl",
"tgt_lang":"kr",
"name":"kanuri",
},
"ti":{
"train_jsonl":"tigrinya_en2ti/kb_en_ti_train.jsonl",
"tgt_lang":"ti",
"name":"tigrinya",
},
}


def load_jsonl (path :str )->List [Dict [str ,Any ]]:
    rows =[]
    with open (path ,"r",encoding ="utf-8")as f :
        for line in f :
            line =line .strip ()
            if not line :
                continue 
            rows .append (json .loads (line ))
    return rows 


def encode_texts_clip (
model :CLIPModel ,
processor :CLIPProcessor ,
texts :List [str ],
device :torch .device ,
batch_size :int =128 ,
)->torch .Tensor :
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
            feats =model .get_text_features (**inputs )
            feats =feats /feats .norm (dim =-1 ,keepdim =True )
            all_embs .append (feats .cpu ())
    return torch .cat (all_embs ,dim =0 )


def encode_images_clip_fullimg (
model :CLIPModel ,
processor :CLIPProcessor ,
image_paths :List [str ],
device :torch .device ,
batch_size :int =64 ,
)->torch .Tensor :
    all_embs :List [torch .Tensor ]=[]
    model .eval ()
    with torch .no_grad ():
        for i in range (0 ,len (image_paths ),batch_size ):
            batch_paths =image_paths [i :i +batch_size ]
            images =[]
            for p in batch_paths :
                img =Image .open (p ).convert ("RGB")
                images .append (img )
            inputs =processor (
            images =images ,
            return_tensors ="pt"
            ).to (device )
            feats =model .get_image_features (**inputs )
            feats =feats /feats .norm (dim =-1 ,keepdim =True )
            all_embs .append (feats .cpu ())
    return torch .cat (all_embs ,dim =0 )


def main ():
    parser =argparse .ArgumentParser ()
    parser .add_argument ("--data_root",type =str ,required =True ,
    help ='VNM-RAG utility script.')
    parser .add_argument ("--lang",type =str ,required =True ,choices =["ha","kr","ti"])
    parser .add_argument ("--clip_path",type =str ,required =True ,
    help ='VNM-RAG utility script.')
    parser .add_argument ("--batch_size",type =int ,default =128 )
    parser .add_argument ("--img_batch_size",type =int ,default =128 )
    parser .add_argument ("--device",type =str ,default ="cuda:0")
    parser .add_argument ("--index_dir_name",type =str ,default ="index_clip_loresmt",
    help ='VNM-RAG utility script.')
    args =parser .parse_args ()

    cfg =LANG2DATA [args .lang ]
    train_jsonl =os .path .join (args .data_root ,cfg ["train_jsonl"])
    index_dir =os .path .join (args .data_root ,args .index_dir_name ,args .lang )
    os .makedirs (index_dir ,exist_ok =True )

    print (f"[INFO] load train jsonl: {train_jsonl }")
    rows =load_jsonl (train_jsonl )
    print (f"[INFO] loaded rows: {len (rows )}")

    metas :List [Dict [str ,Any ]]=[]
    texts :List [str ]=[]
    image_paths :List [str ]=[]

    for idx ,row in enumerate (tqdm (rows ,desc =f"collect metas ({args .lang })")):
        en_text =row ["source"]# English -> low-resource
        tgt_text =row ["target"]
        image_path =row ["image"]

        if not os .path .exists (image_path ):
            raise FileNotFoundError (f"image not found: {image_path }")

        meta ={
        "kb_id":f"{args .lang }_train_{idx :05d}",
        "lang":args .lang ,
        "image_id":row .get ("image_index",row .get ("id",idx )),
        "sample_id":row .get ("id",idx +1 ),
        "orig_index":row .get ("orig_index",idx +1 ),
        "image_path":image_path ,
        "en_text":en_text ,
        "tgt_train":tgt_text ,
        "src_lang":row .get ("src_lang","en"),
        "tgt_lang":row .get ("tgt_lang",cfg ["tgt_lang"]),
        "image_name":row .get ("image_name",os .path .basename (image_path )),
        }

        metas .append (meta )
        texts .append (en_text )
        image_paths .append (image_path )

    device =torch .device (args .device )

    print (f"[INFO] load CLIP model from: {args .clip_path }")
    model =CLIPModel .from_pretrained (args .clip_path ).to (device )
    processor =CLIPProcessor .from_pretrained (args .clip_path )

    print ("[INFO] encode English texts with CLIP text encoder ...")
    text_embs =encode_texts_clip (
    model =model ,
    processor =processor ,
    texts =texts ,
    device =device ,
    batch_size =args .batch_size ,
    )
    print (f"[INFO] text_embs shape = {tuple (text_embs .shape )}")

    print ("[INFO] encode full images with CLIP image encoder ...")
    img_embs =encode_images_clip_fullimg (
    model =model ,
    processor =processor ,
    image_paths =image_paths ,
    device =device ,
    batch_size =args .img_batch_size ,
    )
    print (f"[INFO] img_embs shape = {tuple (img_embs .shape )}")

    meta_path =os .path .join (index_dir ,"train_meta.jsonl")
    text_path =os .path .join (index_dir ,"train_text.pt")
    img_path =os .path .join (index_dir ,"train_img.pt")

    print (f"[INFO] write meta -> {meta_path }")
    with open (meta_path ,"w",encoding ="utf-8")as f :
        for m in metas :
            f .write (json .dumps (m ,ensure_ascii =False )+"\n")

    print (f"[INFO] save text emb -> {text_path }")
    torch .save (text_embs ,text_path )

    print (f"[INFO] save image emb -> {img_path }")
    torch .save (img_embs ,img_path )

    print ("[DONE] LoResMT full-image index built successfully.")


if __name__ =="__main__":
    main ()