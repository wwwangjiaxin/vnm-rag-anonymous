#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import argparse ,json ,os ,re ,string 
from pathlib import Path 
STOP =set ('a an the this that these those is are was were be been of to in on at for with and or as by from it its there here his her their my your our into over under near after before during while'.split ())

def toks (s ):
    s =(s or '').lower ().translate (str .maketrans ('','',string .punctuation ))
    return [x for x in s .split ()if x and x not in STOP and len (x )>1 ]

def uniq (xs ):
    out =[];seen =set ()
    for x in xs :
        if x not in seen :
            out .append (x );seen .add (x )
    return out 

def find_input (root ,lang ,split ):
    candidates =[
    Path (root )/'vl_desc_full'/lang /f'{lang }_vg_{split }.vl_desc.jsonl',
    Path (root )/'vl_desc_full'/lang /f'{split }.qwen3vl_desc.jsonl',
    Path (root )/'vl_desc_full_m30k_task1'/lang /f'{lang }_m30k_task1_{split }.vl_desc.jsonl',
    Path (root )/'vl_desc_full_ummt_task1'/lang /f'{lang }_ummt_task1_{split }.vl_desc.jsonl',
    ]
    for p in candidates :
        if p .is_file ():return str (p )
    raise FileNotFoundError ('Cannot find image-description jsonl. Tried: '+'; '.join (map (str ,candidates )))

def main ():
    ap =argparse .ArgumentParser ()
    ap .add_argument ('--input',default ='')
    ap .add_argument ('--output',default ='')
    ap .add_argument ('--root',default ='')
    ap .add_argument ('--lang',default ='')
    ap .add_argument ('--split',default ='')
    ap .add_argument ('--max_kw',type =int ,default =10 )
    ap .add_argument ('--min_intersection',type =int ,default =2 )
    ap .add_argument ('--hint_prefix',default ='Local visual keywords (for disambiguation only): ')
    ap .add_argument ('--resume',action ='store_true')
    args =ap .parse_args ()
    inp =args .input or find_input (args .root ,args .lang ,args .split )
    out =args .output or str (Path (args .root )/'kw_from_vl_desc_fullimg'/args .lang /f'{args .split }.kw.jsonl')
    os .makedirs (os .path .dirname (out ),exist_ok =True )
    n =0 
    with open (inp ,'r',encoding ='utf-8')as fi ,open (out ,'w',encoding ='utf-8')as fo :
        for line in fi :
            if not line .strip ():continue 
            obj =json .loads (line )
            src =obj .get ('src_en',obj .get ('source',obj .get ('en','')))
            desc =obj .get ('local_hint_en',obj .get ('image_desc_en',obj .get ('description','')))
            src_t =uniq (toks (src ));desc_t =uniq (toks (desc ))
            kws =[x for x in desc_t if x in set (src_t )]
            if len (kws )<args .min_intersection :
                for x in desc_t +src_t :
                    if x not in kws :kws .append (x )
                    if len (kws )>=args .max_kw :break 
            kws =kws [:args .max_kw ]
            obj ['local_kw']=kws 
            obj ['local_kw_hint_en']=args .hint_prefix +', '.join (kws )
            fo .write (json .dumps (obj ,ensure_ascii =False )+'\n')
            n +=1 
    print (f'[OK] wrote {out } lines={n }')
if __name__ =='__main__':main ()
