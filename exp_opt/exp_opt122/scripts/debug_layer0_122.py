import sys,time,torch,gc,numpy as np
from welq.engine.qwen4_engine import Qwen4Engine,V121
from qwen4_ref122 import decode_layer_state_f32, load_config, ExactNF4Module
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextDecoderLayer
DEV='cuda:0'; tok=100
e=Qwen4Engine(V121,verbose=False); e.reset_state(); e.debug_cap={}
# only need layer0; run eager full? too slow? eager one token ~10ms okay full 40; but capture layer0; then stop? engine loops all40; okay 10ms
e.run_token(tok,use_graph=False,sync=True)
cap=e.debug_cap
# stop after L0 by hacking? fine captures L0 only already overwritten? debug_cap keys for L0 saved
del e; gc.collect(); torch.cuda.empty_cache()
# reference layer0 on single token
cfg=load_config(); ld=torch.load(str(V121/'layer_00.pt'),map_location='cpu',weights_only=False)
ng=ExactNF4Module(V121)
from qwen4_ref122 import build_ref_layer
from transformers.models.qwen4_moe.modeling_qwen4_moe import create_compression_mask,create_recurrent_attention_mask,Qwen4MoeTextRotaryEmbedding
layer=build_ref_layer(cfg,0,ld,torch.float32,ng,DEV,8)
layer.rotary=None
# emb
arr=np.memmap(str(V121/'embed_tokens.bin'),dtype=np.uint16,mode='r',shape=(248320,2048))
emb=torch.from_numpy(np.asarray(arr[np.array([[tok]])],dtype=np.uint16).copy()).view(torch.bfloat16).to(DEV,torch.float32)
h0=emb.repeat(1,1,4).contiguous()
def cmp(a,b,n):
 a=a.detach().float().cpu().reshape(-1); b=b.detach().float().cpu().reshape(-1); cos=float((a@b)/(a.norm()*b.norm()+1e-30)); rel=float((a-b).norm()/(b.norm()+1e-30)); print(n,'cos',round(cos,7),'rel',round(rel,6),'max',round(float((a-b).abs().max()),5),'norms',round(float(a.norm()),3),round(float(b.norm()),3),flush=True)
cmp(cap['embed_h'],h0[0,0],'embed')
# reference HC attn
mixed, hyper, inj = layer.attn_hyper_connection(h0)
print('ref mixed',mixed.shape,mixed.dtype,float(mixed.norm()),'inj',inj.tolist(),'ref hnorm?')
cmp(cap['mixed'],mixed.reshape(-1),'mixed')
cmp(cap['inj'],inj.reshape(-1),'inj')
# ref hc internals compute normed etc
hn=layer.attn_hyper_connection.hc_norm(h0)
cmp(cap['hc_normed'],hn.reshape(-1),'hc_normed')
# hc down/up
dn=layer.attn_hyper_connection.input_mix_weight_down(hn); dw=torch.nn.functional.silu(dn/layer.attn_hyper_connection.hc_count)
cmp(cap['hc_w'],dw.reshape(-1),'hc_w')
up=layer.attn_hyper_connection.input_mix_weight_up(dw)
cmp(cap['hc_up'],up.reshape(-1),'hc_up')
# ref GDN
with torch.no_grad():
    # run layer.linear_attn alone
    am=torch.ones((1,1),dtype=torch.long,device=DEV); dummy=torch.empty((1,1,2048),dtype=torch.float32,device=DEV)
    convm=create_recurrent_attention_mask(config=cfg,inputs_embeds=dummy,attention_mask=am,cache=None)
    out=layer.linear_attn(mixed, cache=None, attention_mask=convm)
cmp(out.reshape(-1),((cap['attn_h']-h0.reshape(-1))/cap['inj'].repeat_interleave(2048) if False else out.reshape(-1)),'gdn_out?')
# engine attn_h compare via computing injection from out
href=(h0 + (out.reshape(1,1,1,2048)*inj.reshape(1,1,4,1)).flatten(-2)).reshape(-1)
cmp(cap['attn_h'],href,'attn_h')
# compare subpieces GDN: need layer.linear_attn forward internals; just compare qkv_proj etc by modules
la=layer.linear_attn
qkv_ref=la.in_proj_qkv(mixed)
cmp(cap['qkv_proj'],qkv_ref.reshape(-1),'qkv_proj')
z_ref=la.in_proj_z(mixed)
cmp(cap['z_proj'],z_ref.reshape(-1),'z_proj')
b_ref=la.in_proj_b(mixed); a_ref=la.in_proj_a(mixed)
cmp(cap['gdn_ba'][:32],b_ref.reshape(-1),'gdn_b'); cmp(cap['gdn_ba'][32:],a_ref.reshape(-1),'gdn_a')
print('--- MLP path ---')
with torch.no_grad():
    m_in = layer.attn_hyper_connection(h0)[0]
    m_out = layer.linear_attn(m_in, cache=None, attention_mask=None)
    m_inj = layer.attn_hyper_connection(h0)[2]
    h_att = (h0 + (m_out.reshape(1,1,1,2048)*m_inj.reshape(1,1,4,1)).flatten(-2)).reshape(1,1,8192)
    mm, mh, mi = layer.mlp_hyper_connection(h_att)
    cmp(cap['mlp_mixed'],mm.reshape(-1),'mlp_mixed')
    cmp(cap['mlp_inj'],mi.reshape(-1),'mlp_inj')
    cmp(cap['mlp_hc_normed'],layer.mlp_hyper_connection.hc_norm(h_att).reshape(-1),'mlp_hc_normed')
    x=mm.reshape(1,2048)
    rl, rs, ri = layer.mlp.gate(x)
    cmp(cap['router_logits'],rl.reshape(-1),'router_logits')
    print('top ids eng',cap['top8_ids'].tolist(),'ref',ri.tolist())
    cmp(cap['top8_w'],rs.reshape(-1),'router_w')
    sg=layer.mlp.shared_expert.gate_proj(x); su=layer.mlp.shared_expert.up_proj(x)
    cmp(cap['shared_gate'],sg.reshape(-1),'shared_gate'); cmp(cap['shared_up'],su.reshape(-1),'shared_up')
    act=layer.mlp.shared_expert.act_fn(sg)*su
    sd=layer.mlp.shared_expert.down_proj(act)
    ex_out=layer.mlp.experts(x,ri,rs)
    cmp(cap['y_part'].reshape(8,2048).sum(0),ex_out.reshape(-1),'routed_out')
    gate_val=torch.sigmoid(layer.mlp.shared_expert_gate(x))
    moe_out=ex_out + gate_val*sd
    cmp(cap['shared_gate_logit'].reshape(-1),layer.mlp.shared_expert_gate(x).reshape(-1),'shared_gate_logit') if 'shared_gate_logit' in cap else None
    cmp(cap['y_gu'], layer.mlp.experts.gate_up_proj, 'y_gu wrong?') if False else None
    # final layer output
    h_mlp=(h_att + (moe_out.reshape(1,1,1,2048)*mi.reshape(1,1,4,1)).flatten(-2)).reshape(1,1,8192)
    cmp(cap['L0_h'],h_mlp.reshape(-1),'L0_h')
print('--- MoE slots ---')
from packed118 import decode_welq_packed_float
with torch.no_grad():
    x = mm.reshape(2048)
    ygu_eng = cap['y_gu'].reshape(8,1024)
    yp_eng = cap['y_part'].reshape(8,2048)
    ids_eng = [int(v) for v in cap['top8_ids'].tolist()]
    wts_eng = cap['top8_w']
    for ae,eid in enumerate(ids_eng):
        for rate in ['2.0','2.5','3.0']:
            grp=ld['experts']['gateup'][rate]; ia=list(grp['expert_ids'])
            if eid in ia: ig=ia.index(eid); ggu=grp; break
        for rate in ['2.0','2.5','3.0']:
            grp=ld['experts']['down'][rate]; ia=list(grp['expert_ids'])
            if eid in ia: idn=ia.index(eid); gdn=grp; break
        Wgu=decode_welq_packed_float(ggu['packed'][ig:ig+1],ggu['su'][ig:ig+1],ggu['sv'][ig:ig+1],ggu['Delta'][ig:ig+1],1024,2048,int(ggu['k']),int(ggu['L']),int(ggu['n_lut']),device=DEV)[0].float()
        Wdn=decode_welq_packed_float(gdn['packed'][idn:idn+1],gdn['su'][idn:idn+1],gdn['sv'][idn:idn+1],gdn['Delta'][idn:idn+1],2048,512,int(gdn['k']),int(gdn['L']),int(gdn['n_lut']),device=DEV)[0].float()
        yg=Wgu@x; act=torch.nn.functional.silu(yg[:512])*yg[512:]; yd=Wdn@act
        cmp(ygu_eng[ae],yg,f'yg slot{ae} eid{eid} k{int(ggu["k"])}')
        cmp(yp_eng[ae],wts_eng[ae]*yd,f'yp slot{ae} eid{eid} k{int(gdn["k"])}')
        print('  norms eng',float(ygu_eng[ae].norm()),float(yp_eng[ae].norm()),'ref',float(yg.norm()),float((wts_eng[ae]*yd).norm()),'w',float(wts_eng[ae]))
