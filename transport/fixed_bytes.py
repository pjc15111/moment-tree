"""Prepare only the byte slices used by the existing mini Nano protocol."""
from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'nano'))
from pair_probe import corpus

if __name__=='__main__':
    first,count=map(int,sys.argv[2:4]) if len(sys.argv)>2 else (0,3)
    train,valid=corpus(max(100000,(first+count)*2048),int(sys.argv[4]) if len(sys.argv)>4 else 200000)
    assert len(valid)>=(first+count)*8192+1
    if len(sys.argv)>4:train=train.byte()
    torch.save((train,valid[first*8192:(first+count)*8192+1].clone()),sys.argv[1])
