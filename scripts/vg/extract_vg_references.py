import csv 
from pathlib import Path 
import argparse 

parser =argparse .ArgumentParser ()
parser .add_argument ("--csv",type =str ,required =True )
parser .add_argument ("--col",type =str ,required =True ,help ='VNM-RAG utility script.')
parser .add_argument ("--out",type =str ,required =True )
args =parser .parse_args ()

csv_path =Path (args .csv )
out_path =Path (args .out )
out_path .parent .mkdir (parents =True ,exist_ok =True )

with csv_path .open ("r",encoding ="utf-8")as f_in ,out_path .open ("w",encoding ="utf-8")as f_out :
    reader =csv .DictReader (f_in )
    for row in reader :
        tgt =(row [args .col ]or "").strip ()
        f_out .write (tgt +"\n")
