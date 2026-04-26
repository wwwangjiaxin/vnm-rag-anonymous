#!/usr/bin/env python
# -*- coding: utf-8 -*-

'VNM-RAG utility script.'

import os 
import json 
import argparse 
from typing import Any ,Dict ,List ,Optional 

import torch 
from PIL import Image 
from tqdm import tqdm 
from transformers import CLIPProcessor ,CLIPModel 


def iter_jsonl (path :str ):
    with open (path ,"r",encoding ="utf-8")as f :
        for line in f :
            line =line .strip ()
            if line :
                yield json .loads (line )


def ensure_dir (p :str ):
    os .makedirs (p ,exist_ok =True )


@torch .inference_mode ()
def encode_texts_clip (model :CLIPModel ,processor :CLIPProcessor ,
texts :List [str ],device :torch .device )->torch .Tensor :
    all_embs =[]
    model .eval ()
    for i in range (0 ,len (texts ),128 ):
        batch =texts [i :i +128 ]
        inputs =processor (text =batch ,return_tensors ="pt",padding =True ,truncation =True ).to (device )
        feats =model .get_text_features (**inputs )
        feats =feats /feats .norm (dim =-1 ,keepdim =True )
        all_embs .append (feats .cpu ())
    return torch .cat (all_embs ,dim =0 )


@torch .inference_mode ()
def encode_images_clip (model :CLIPModel ,processor :CLIPProcessor ,
image_ids :List [Any ],images_root :str ,device :torch .device )->torch .Tensor :
    all_embs =[]
    model .eval ()
    exts =[".jpg",".jpeg",".png",".webp"]
    for i in range (0 ,len (image_ids ),64 ):
        batch_ids =image_ids [i :i +64 ]
        imgs =[]
        for image_id in batch_ids :
            base =str (image_id )
            path =None 
            for ext in exts :
                p =os .path .join (images_root ,base +ext )
                if os .path .isfile (p ):
                    path =p 
                    break 
            if path is None :
                p2 =os .path .join (images_root ,base )
                if os .path .isfile (p2 ):
                    path =p2 
            if path is None :
                raise FileNotFoundError (f"Cannot find image for id={image_id } under {images_root }")
            imgs .append (Image .open (path ).convert ("RGB"))

        inputs =processor (images =imgs ,return_tensors ="pt").to (device )
        feats =model .get_image_features (**inputs )
        feats =feats /feats .norm (dim =-1 ,keepdim =True )
        all_embs .append (feats .cpu ())
    return torch .cat (all_embs ,dim =0 )


def main ():
    ap =argparse .ArgumentParser ()
    ap .add_argument ("--data_root",type =str ,required =True ,help ="dataset root (see README)")
    ap .add_argument ("--lang",type =str ,required =True ,choices =["de","fr","cs"])
    ap .add_argument ("--split",type =str ,required =True ,help ="e.g. train / test_2016_flickr")
    ap .add_argument ("--clip_path",type =str ,required =True ,help ="local CLIP model dir, e.g. clip_model")

    ap .add_argument ("--mode",type =str ,required =True ,choices =["text","img","fusion"])
    ap .add_argument ("--alpha",type =float ,default =0.9 ,help ="fusion weight for text; image weight = 1-alpha")
    ap .add_argument ("--top_k",type =int ,default =4 )

    ap .add_argument ("--kb_dir_name",type =str ,default ="kb_multi30k_task1")
    ap .add_argument ("--images_dir_name",type =str ,default ="images_multi30k")
    ap .add_argument ("--index_dir_name",type =str ,default ="index_clip_full_m30k_task1")
    ap .add_argument ("--out_dir_name",type =str ,default ="retrieved_clip_full_m30k_task1")

    ap .add_argument ("--input_json",type =str ,default =None ,
    help ="optional: explicit query jsonl; default is {data_root}/{kb_dir_name}/{lang}/{lang}_m30k_task1_{split}.jsonl")
    ap .add_argument ("--device",type =str ,default ="cuda:0")
    args =ap .parse_args ()

    data_root =args .data_root 
    lang =args .lang 
    split =args .split 

    input_json =args .input_json or os .path .join (
    data_root ,args .kb_dir_name ,lang ,f"{lang }_m30k_task1_{split }.jsonl"
    )
    images_root =os .path .join (data_root ,args .images_dir_name )

    index_dir =os .path .join (data_root ,args .index_dir_name ,lang )
    meta_path =os .path .join (index_dir ,"train_meta.jsonl")
    text_path =os .path .join (index_dir ,"train_text.pt")
    img_path =os .path .join (index_dir ,"train_img.pt")

    if not (os .path .isfile (meta_path )and os .path .isfile (text_path )and os .path .isfile (img_path )):
        raise FileNotFoundError (
        f"Missing index files under {index_dir }. Run scripts/multi30k/10_build_clip_index_fullimg.py first."
        )

    print (f"[INFO] input_json: {input_json }")
    print (f"[INFO] images_root: {images_root }")
    print (f"[INFO] index_dir: {index_dir }")

    queries =list (iter_jsonl (input_json ))
    metas =[obj for obj in iter_jsonl (meta_path )]
    doc_text =torch .load (text_path )# (N, D)
    doc_img =torch .load (img_path )# (N, D)

    use_text =args .mode in ("text","fusion")
    use_img =args .mode in ("img","fusion")

    device =torch .device (args .device )
    model =CLIPModel .from_pretrained (args .clip_path ).to (device )
    processor =CLIPProcessor .from_pretrained (args .clip_path )

    q_text =None 
    q_img =None 

    if use_text :
        texts =[q .get ("src_en","")for q in queries ]
        print ("[INFO] encoding query texts with CLIP ...")
        q_text =encode_texts_clip (model ,processor ,texts ,device =device )# (Nq, D)

    if use_img :
        q_image_ids =[q .get ("image_id")for q in queries ]
        print ("[INFO] encoding query images with CLIP (full image) ...")
        q_img =encode_images_clip (model ,processor ,q_image_ids ,images_root =images_root ,device =device )# (Nq, D)

        # doc matrix
    doc_mat =None 
    if args .mode =="text":
        doc_mat =doc_text .to (device )
    elif args .mode =="img":
        doc_mat =doc_img .to (device )
    else :
        dt =doc_text .to (device )
        di =doc_img .to (device )
        doc_mat =args .alpha *dt +(1.0 -args .alpha )*di 
        doc_mat =doc_mat /doc_mat .norm (dim =-1 ,keepdim =True )

    out_dir =os .path .join (data_root ,args .out_dir_name ,lang )
    ensure_dir (out_dir )

    # naming aligned to downstream distill script
    if args .mode =="fusion":
        out_name =f"{split }_from_train_fusion_a{args .alpha :.2f}_top{args .top_k }.jsonl"
    else :
        out_name =f"{split }_from_train_{args .mode }_top{args .top_k }.jsonl"
    out_path =os .path .join (out_dir ,out_name )
    print (f"[INFO] writing -> {out_path }")

    with open (out_path ,"w",encoding ="utf-8")as fw :
        for i ,q in tqdm (list (enumerate (queries )),total =len (queries ),desc =f"retrieve({lang },{split },{args .mode })"):
            if args .mode =="text":
                q_vec =q_text [i ].to (device )
            elif args .mode =="img":
                q_vec =q_img [i ].to (device )
            else :
                qt =q_text [i ].to (device )
                qi =q_img [i ].to (device )
                q_vec =args .alpha *qt +(1.0 -args .alpha )*qi 
                q_vec =q_vec /q_vec .norm (dim =-1 ,keepdim =True )

            scores =torch .matmul (doc_mat ,q_vec )# (N,)
            topk =min (args .top_k ,scores .shape [0 ])
            top_scores ,top_idx =torch .topk (scores ,k =topk )

            retrieved =[]
            for rank ,(doc_i ,sc )in enumerate (zip (top_idx .tolist (),top_scores .tolist ()),start =1 ):
                m =metas [doc_i ]
                retrieved .append ({
                "rank":rank ,
                "score":float (sc ),
                "kb_id":m .get ("kb_id"),
                "image_id":m .get ("image_id"),
                "image_path":m .get ("image_path"),
                "en_text":m .get ("en_text"),
                "tgt_train":m .get ("tgt_train"),
                })

            out_obj =dict (q )
            out_obj ["retrieved"]=retrieved 
            out_obj ["meta_retrieve"]={
            "mode":args .mode ,
            "alpha":args .alpha if args .mode =="fusion"else None ,
            "top_k":args .top_k ,
            "index_dir":index_dir ,
            }
            fw .write (json .dumps (out_obj ,ensure_ascii =False )+"\n")


if __name__ =="__main__":
    main ()
