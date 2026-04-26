#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Leakage-aware filtering for VNM-RAG retrieval outputs.
Removes same-image neighbors, identical canonical captions, and near-duplicate captions.
"""
import argparse ,json ,os ,re ,string 
from pathlib import Path 

PUNCT =str .maketrans ('','',string .punctuation +'“”‘’«»，。！？；：、（）【】《》')

def canon (x ):
    return re .sub (r'\s+',' ',str (x or '').lower ().translate (PUNCT )).strip ()

def tris (x ):
    x =canon (x ).replace (' ','')
    if not x :return set ()
    if len (x )<3 :return {x }
    return {x [i :i +3 ]for i in range (len (x )-2 )}

def jac (a ,b ):
    if not a and not b :return 1.0 
    if not a or not b :return 0.0 
    return len (a &b )/max (1 ,len (a |b ))

def first (obj ,keys ):
    for k in keys :
        v =obj .get (k )
        if v not in (None ,''):
            return v 
    return None 

def q_text (obj ):return str (first (obj ,['src_en','en','source','source_en','caption_en','query_en','text'])or '')
def r_text (obj ):return str (first (obj ,['en_text','src_en','caption_en','source_en','text_en','text'])or '')
def img_id (obj ):
    v =first (obj ,['image_id','img_id','image','image_path'])
    return str (v )if v is not None else None 

def read_jsonl (p ):
    with open (p ,'r',encoding ='utf-8')as f :
        for line in f :
            line =line .strip ()
            if line :yield json .loads (line )

def write_jsonl (p ,rows ):
    os .makedirs (os .path .dirname (p ),exist_ok =True )
    with open (p ,'w',encoding ='utf-8')as f :
        for obj in rows :
            f .write (json .dumps (obj ,ensure_ascii =False )+'\n')

def filter_file (in_path ,out_path ,keep_k ,near_dup ):
    rows =[];stats ={'rows':0 ,'before':0 ,'after':0 ,'same_image':0 ,'identical_caption':0 ,'near_duplicate':0 }
    for obj in read_jsonl (in_path ):
        stats ['rows']+=1 
        qtxt =q_text (obj );qc =canon (qtxt );qt =tris (qtxt );qi =img_id (obj )
        retrieved =obj .get ('retrieved',[])
        if not isinstance (retrieved ,list ):retrieved =[]
        stats ['before']+=len (retrieved )
        new =[]
        for r in retrieved :
            if not isinstance (r ,dict ):continue 
            if qi is not None and img_id (r )is not None and qi ==img_id (r ):
                stats ['same_image']+=1 ;continue 
            rt =r_text (r );rc =canon (rt )
            if qc and rc and qc ==rc :
                stats ['identical_caption']+=1 ;continue 
            if qt and rc and jac (qt ,tris (rt ))>=near_dup :
                stats ['near_duplicate']+=1 ;continue 
            new .append (r )
        if keep_k and keep_k >0 :new =new [:keep_k ]
        obj ['retrieved']=new 
        stats ['after']+=len (new )
        rows .append (obj )
    write_jsonl (out_path ,rows )
    with open (out_path +'.report.json','w',encoding ='utf-8')as f :
        json .dump ({'input':in_path ,'output':out_path ,**stats },f ,ensure_ascii =False ,indent =2 )
    print (json .dumps ({'input':in_path ,'output':out_path ,**stats },ensure_ascii =False ))

def main ():
    ap =argparse .ArgumentParser ()
    ap .add_argument ('--data_root',default ='')
    ap .add_argument ('--lang',default ='')
    ap .add_argument ('--langs',default ='')
    ap .add_argument ('--split',default ='')
    ap .add_argument ('--in_dir_name',default ='')
    ap .add_argument ('--out_dir_name',default ='')
    ap .add_argument ('--topk',type =int ,default =4 )
    ap .add_argument ('--alpha',type =float ,default =0.90 )
    ap .add_argument ('--in_root',default ='')
    ap .add_argument ('--out_root',default ='')
    ap .add_argument ('--keep_top_k',type =int ,default =0 )
    ap .add_argument ('--near_dup_threshold',type =float ,default =0.85 )
    args =ap .parse_args ()
    langs =[]
    if args .lang :langs .append (args .lang )
    if args .langs :langs +=[x .strip ()for x in args .langs .split (',')if x .strip ()]
    langs =list (dict .fromkeys (langs ))
    if not langs :raise SystemExit ('Provide --lang or --langs')
    if args .in_root and args .out_root :
        in_root =Path (args .in_root );out_root =Path (args .out_root )
    else :
        in_root =Path (args .data_root )/args .in_dir_name 
        out_root =Path (args .data_root )/args .out_dir_name /args .in_dir_name 
    keep_k =args .keep_top_k if args .keep_top_k >0 else args .topk 
    for lang in langs :
        in_dir =in_root /lang 
        if not in_dir .is_dir ():
            print (f'[WARN] missing directory: {in_dir }')
            continue 
        files =sorted (in_dir .glob ('*.jsonl'))
        if args .split :
            sf =[p for p in files if p .name .startswith (args .split +'_')or ('_'+args .split +'_')in p .name or p .stem ==args .split ]
            files =sf or files 
        for p in files :
            filter_file (str (p ),str (out_root /lang /p .name ),keep_k ,args .near_dup_threshold )
if __name__ =='__main__':main ()
