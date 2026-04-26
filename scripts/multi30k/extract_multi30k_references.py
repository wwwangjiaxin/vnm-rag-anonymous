
import argparse 
import json 
from pathlib import Path 

def main ():
    ap =argparse .ArgumentParser ()
    ap .add_argument ("--jsonl",required =True ,help ="input jsonl")
    ap .add_argument ("--out",required =True ,help ="output ref txt")
    ap .add_argument ("--field",default ="tgt",help ="field name to extract, default=tgt")
    args =ap .parse_args ()

    in_path =Path (args .jsonl )
    out_path =Path (args .out )
    out_path .parent .mkdir (parents =True ,exist_ok =True )

    if not in_path .exists ():
        raise FileNotFoundError (f"Input jsonl not found: {in_path }")

    n =0 
    miss =0 
    with in_path .open ("r",encoding ="utf-8")as fi ,out_path .open ("w",encoding ="utf-8")as fo :
        for line in fi :
            line =line .strip ()
            if not line :
                continue 
            obj =json .loads (line )
            ref =obj .get (args .field ,"")
            if ref is None :
                ref =""
            ref =str (ref ).strip ()
            if ref =="":
                miss +=1 
            fo .write (ref +"\n")
            n +=1 

    print (f"[OK] input={in_path }")
    print (f"[OK] out  ={out_path }")
    print (f"[STAT] lines={n } empty_refs={miss }")

if __name__ =="__main__":
    main ()

