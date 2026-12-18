"""exp124: full/smoke Mia-11 eval of v123 with WELQ-Engram-v2 compact table."""
import sys, os, json, argparse
from pathlib import Path
ROOT=Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
for p in [ROOT, ROOT/'exp_opt/exp_opt118/scripts', ROOT/'exp_opt/exp_opt119/scripts', ROOT/'exp_opt/exp_opt115/work/pydeps']:
    if str(p) not in sys.path: sys.path.insert(0,str(p))
import packed118, qwen4_packed118
import eval_packed118 as E
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--ckpt',required=True); ap.add_argument('--engram-dir',required=True)
    ap.add_argument('--split',default='full'); ap.add_argument('--model-label',default='welq_v123_engram_v2')
    ap.add_argument('--out',required=True)
    args=ap.parse_args()
    ckpt=Path(args.ckpt); d=Path(args.engram_dir)
    assert (ckpt/'layer_00.pt').exists() and (d/'table.npy').exists()
    packed118.CKPT=ckpt; E.CKPT=ckpt
    E.CE_FULL_NF4=d; E.CE_FULL_BF16=d
    # also patch forensic module globals used by layer decode wrapper? eval_packed118.make_layer_from_packed uses compact_nf4_dir passed; SparseNGramEmbedding loads both table/lut from same dir (symlink lut present)
    sys.argv=[sys.argv[0],'--task','welq','--split',args.split,'--model-label',args.model_label,
              '--out',args.out]
    E.main()
if __name__=='__main__': main()
