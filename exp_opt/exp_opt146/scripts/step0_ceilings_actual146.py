"""Correct exact abliter8 ceilings using all tensors in safetensors headers (incl. unlisted exact conv/A_log/router)."""
import json, os, sys
from pathlib import Path
ROOT=Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path.insert(0,str(ROOT/'exp_opt/exp_opt146/scripts'))
import common146 as C
b=C.load_abliter8_budgets()
rec=dict(kind='step0_ceilings_actual146', source='abliter8 safetensors headers_info.json (all tensors)',
         ceilings=dict(embed_tokens=b['embed'], lm_head=b['lm_head'], text_layers=b['text_layers'],
                       text_final=b['final'], text_total_excl_vision_mtp=b['text_total_excl_vision_mtp'],
                       total_all_tensors=b['text_total_excl_vision_mtp']+b['other']),
         text_layers_breakdown=dict(exact=sum(b['exact']), dense_quant=sum(b['dense']), experts=sum(b['expert'])),
         per_layer=dict(layer=b['layer'], exact=b['exact'], dense=b['dense'], expert=b['expert']))
C.append(C.RES/'step0_ceilings_actual146.jsonl', rec)
print(json.dumps(rec['ceilings'], indent=2))
