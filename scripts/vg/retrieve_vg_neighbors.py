#!/usr/bin/env python
# -*- coding: utf-8 -*-

'VNM-RAG utility script.'


import os 
import json 
import argparse 
from typing import List ,Dict ,Any 

import torch 
from PIL import Image 
from tqdm import tqdm 

from transformers import CLIPModel ,CLIPProcessor 


def load_jsonl (path :str )->List [Dict [str ,Any ]]:
    data =[]
    with open (path ,"r",encoding ="utf-8")as f :
        for line in f :
            line =line .strip ()
            if not line :
                continue 
            data .append (json .loads (line ))
    return data 


def save_jsonl (path :str ,data :List [Dict [str ,Any ]]):
    os .makedirs (os .path .dirname (path ),exist_ok =True )
    with open (path ,"w",encoding ="utf-8")as f :
        for obj in data :
            f .write (json .dumps (obj ,ensure_ascii =False )+"\n")


def _safe_int (x )->int :
    try :
        return int (round (float (x )))
    except Exception :
        return int (x )


def _crop_pil (img :Image .Image ,bbox :Dict [str ,Any ])->Image .Image :
    if bbox is None :
        raise ValueError ('VNM-RAG utility script.')
    W ,H =img .size 
    x =max (0 ,min (_safe_int (bbox ["x"]),W -1 ))
    y =max (0 ,min (_safe_int (bbox ["y"]),H -1 ))
    w =max (1 ,_safe_int (bbox ["w"]))
    h =max (1 ,_safe_int (bbox ["h"]))
    x2 =max (x +1 ,min (x +w ,W ))
    y2 =max (y +1 ,min (y +h ,H ))
    return img .crop ((x ,y ,x2 ,y2 ))


def encode_texts_clip (model :CLIPModel ,processor :CLIPProcessor ,
texts :List [str ],device :torch .device )->torch .Tensor :
    all_embs =[]
    model .eval ()
    with torch .no_grad ():
        for i in range (0 ,len (texts ),128 ):
            batch =texts [i :i +128 ]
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


def encode_images_clip_bbox (model :CLIPModel ,processor :CLIPProcessor ,
queries :List [Dict [str ,Any ]],images_root :str ,
device :torch .device )->torch .Tensor :
    'VNM-RAG utility script.'
    all_embs =[]
    model .eval ()
    with torch .no_grad ():
        for i in range (0 ,len (queries ),64 ):
            batch =queries [i :i +64 ]
            imgs =[]
            for q in batch :
                image_id =int (q ["image_id"])
                path =os .path .join (images_root ,f"{image_id }.jpg")
                img =Image .open (path ).convert ("RGB")
                imgs .append (img )

            inputs =processor (
            images =imgs ,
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
    parser .add_argument ("--lang",type =str ,required =True ,
    choices =["hi","bn","ha","ma"])
    parser .add_argument ("--split",type =str ,required =True ,
    choices =["dev","test","challenge"])
    parser .add_argument ("--input_json",type =str ,required =True ,
    help ='VNM-RAG utility script.')
    parser .add_argument ("--mode",type =str ,required =True ,
    choices =["text","img","fusion"])
    parser .add_argument ("--alpha",type =float ,default =0.5 ,
    help ='VNM-RAG utility script.')
    parser .add_argument ("--top_k",type =int ,default =4 )
    parser .add_argument ("--clip_path",type =str ,required =True ,
    help ='VNM-RAG utility script.')
    parser .add_argument ("--device",type =str ,default ="cuda:0")

    # Implementation note.
    parser .add_argument ("--index_dir_name",type =str ,default ="index_clip")
    parser .add_argument ("--out_dir_name",type =str ,default ="retrieved_clip_full")

    args =parser .parse_args ()

    lang =args .lang 
    split =args .split 
    device =torch .device (args .device )

    # Implementation note.
    index_dir =os .path .join (args .data_root ,args .index_dir_name ,lang )
    meta_path =os .path .join (index_dir ,"train_meta.jsonl")
    text_path =os .path .join (index_dir ,"train_text.pt")
    img_path =os .path .join (index_dir ,"train_img.pt")

    if not os .path .exists (meta_path ):
        raise FileNotFoundError (meta_path )
    if not os .path .exists (text_path )or not os .path .exists (img_path ):
        raise FileNotFoundError ('VNM-RAG utility script.')

    print (f"[INFO] Loading meta: {meta_path }")
    metas =load_jsonl (meta_path )
    print (f"[INFO] Loading train_text: {text_path }")
    train_text =torch .load (text_path )# (N, D)
    print (f"[INFO] Loading train_img: {img_path }")
    train_img =torch .load (img_path )# (N, D)

    assert train_text .shape ==train_img .shape ,'VNM-RAG utility script.'
    n_docs ,dim =train_text .shape 
    print (f"[INFO] Number of index entries: {n_docs }, dimension: {dim }")

    # Implementation note.
    print (f"[INFO] Loading CLIP model: {args .clip_path }")
    model =CLIPModel .from_pretrained (args .clip_path ).to (device )
    processor =CLIPProcessor .from_pretrained (args .clip_path )

    # Implementation note.
    print (f"[INFO] Loading query file: {args .input_json }")
    queries =load_jsonl (args .input_json )
    print (f"[INFO] Total {len (queries )} samples")

    images_root =os .path .join (args .data_root ,"images")

    # Implementation note.
    use_text =args .mode in ["text","fusion"]
    use_img =args .mode in ["img","fusion"]

    q_text =None 
    q_img =None 

    if use_text :
        texts =[q .get ("src_en","")for q in queries ]
        print ('VNM-RAG utility script.')
        q_text =encode_texts_clip (model ,processor ,texts ,device =device )# (Nq, D)

    if use_img :
        print ('VNM-RAG utility script.')
        q_img =encode_images_clip_bbox (
        model ,processor ,queries ,
        images_root =images_root ,
        device =device 
        )# (Nq, D)

        # Implementation note.
    train_text =train_text .to (device )
    train_img =train_img .to (device )

    if args .mode =="text":
        doc_mat =train_text 
    elif args .mode =="img":
        doc_mat =train_img 
    else :# fusion
        doc_mat =args .alpha *train_text +(1.0 -args .alpha )*train_img 
        doc_mat =doc_mat /doc_mat .norm (dim =-1 ,keepdim =True )

    results =[]

    for i ,q in tqdm (enumerate (queries ),total =len (queries ),desc =f"retrieve_fullimg ({args .mode })"):
    # Implementation note.
        if args .mode =="text":
            q_vec =q_text [i ].to (device )
        elif args .mode =="img":
            q_vec =q_img [i ].to (device )
        else :# fusion
            qt =q_text [i ].to (device )
            qi =q_img [i ].to (device )
            q_vec =args .alpha *qt +(1.0 -args .alpha )*qi 
            q_vec =q_vec /q_vec .norm (dim =-1 ,keepdim =True )

            # Implementation note.
        with torch .no_grad ():
            scores =torch .matmul (doc_mat ,q_vec )# (N,)
            topk =min (args .top_k ,scores .shape [0 ])
            top_scores ,top_idx =torch .topk (scores ,k =topk )

        retrieved =[]
        for rank ,(doc_i ,sc )in enumerate (zip (top_idx .tolist (),top_scores .tolist ()),start =1 ):
            m =metas [doc_i ]
            retrieved .append ({
            "rank":rank ,
            "score":float (sc ),
            "kb_id":m ["kb_id"],
            "image_id":m ["image_id"],
            "image_path":m ["image_path"],
            "en_text":m ["en_text"],
            "tgt_train":m ["tgt_train"],
            })

        out_obj ={
        "lang":lang ,
        "split":split ,
        "sample_index":q .get ("sample_index",i ),
        "image_id":q ["image_id"],
        "bbox":q .get ("bbox",None ),
        "src_en":q .get ("src_en",""),
        "tgt":q .get ("tgt",None ),
        "retrieved":retrieved ,
        }
        results .append (out_obj )

        # Implementation note.
    out_dir =os .path .join (args .data_root ,args .out_dir_name ,lang )
    os .makedirs (out_dir ,exist_ok =True )

    if args .mode =="text":
        out_name =f"{split }_from_train_text_top{args .top_k }.jsonl"
    elif args .mode =="img":
        out_name =f"{split }_from_train_img_top{args .top_k }.jsonl"
    else :
        out_name =f"{split }_from_train_fusion_a{args .alpha :.2f}_top{args .top_k }.jsonl"

    out_path =os .path .join (out_dir ,out_name )
    print (f"[INFO] Writing retrieval results: {out_path }")
    save_jsonl (out_path ,results )
    print ('VNM-RAG utility script.')


if __name__ =="__main__":
    main ()
