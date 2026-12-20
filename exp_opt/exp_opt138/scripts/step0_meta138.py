"""exp138 Step 0: lock Muse-Glimmer spec + exact Honkware 2.5bpw text byte ceiling."""
from __future__ import annotations
import os, sys, json, time
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt138/scripts')]
import common138 as C


def main():
    out = C.RES / 'step0_meta138.jsonl'
    if out.exists():
        out.unlink()
    m, t = C.model_meta()
    honk, tmeta = C.honk_meta()
    # Exact Honkware tensor bucket bytes from range-fetched safetensors headers.
    cats = honk['cats']
    # text_layers includes 4 norms per layer (52*4=208), final norm is separate in text_norm
    layer_norms = 208 * 6656 * 2
    final_norm = 6656 * 2
    assert cats['text_layers'] == 7_879_534_208 and cats['text_norm'] == 13_312
    matrix_bytes_ceil = cats['text_layers'] - layer_norms
    # Our budget: layers bucket includes 4 norms + matrix bytes; final norm kept exact BF16 in non_layer.
    # Requirement: text layers excl lm_head bucket <= Honkware text layers + final norm.
    text_bucket_ceil = cats['text_layers'] + cats['text_norm']
    assert matrix_bytes_ceil == 7_876_765_312
    assert text_bucket_ceil == 7_879_547_520
    assert cats['lm_head'] == 1_009_360_644
    assert cats['embed_tokens'] == 2_689_662_976
    assert cats['vision'] == 1_450_427_580
    assert honk['total'] == 13_028_998_720
    rec = dict(
        kind='meta138',
        muse_repo=C.BF16_REPO, honk_repo=C.HONK_REPO, assistant_repo=C.ASSIST_REPO,
        license='Apache-2.0', gated=False,
        n_layers=t['num_hidden_layers'],
        local_layers=sum(1 for x in t['layer_types'] if x == 'sliding_attention'),
        global_layers=sum(1 for x in t['layer_types'] if x == 'full_attention'),
        local_layer_ids=[i for i, x in enumerate(t['layer_types']) if x == 'sliding_attention'],
        global_layer_ids=[i for i, x in enumerate(t['layer_types']) if x == 'full_attention'],
        hidden_size=t['hidden_size'], intermediate_size=t['intermediate_size'],
        q_heads=t['num_attention_heads'], kv_heads=t['num_key_value_heads'], head_dim=t['head_dim'],
        vocab=t['vocab_size'], sliding_window=t['sliding_window'],
        layer_rope_theta=t['layer_rope_theta'],
        qk_scale_factor=t['qk_scale_factor'], output_multiplier=t['output_multiplier'],
        final_logit_softcapping=t['final_logit_softcapping'],
        rms_norm_eps=t['rms_norm_eps'], post_norm_eps=t['post_norm_eps'],
        hidden_activation=t['hidden_activation'],
        honk_bits=honk.get('total'), honk_exact_total_bytes=honk['total'],
        honk_bucket_bytes=dict(
            text_layers=cats['text_layers'], text_final_norm=cats['text_norm'],
            text_layers_incl_final_norm=text_bucket_ceil,
            text_linear_matrices=matrix_bytes_ceil,
            lm_head=cats['lm_head'], embed_tokens=cats['embed_tokens'], vision=cats['vision'],
            text_all_excl_vision=cats['text_layers'] + cats['text_norm'] + cats['lm_head'] + cats['embed_tokens'],
        ),
        honk_text_ceilings=dict(
            text_layers_bucket=text_bucket_ceil,
            text_linear_matrices=matrix_bytes_ceil,
            lm_head=cats['lm_head'],
            embed_tokens=cats['embed_tokens'],
        ),
        honk_quantization_config=json.load(open(C.META / 'honk_quantization_config.json'))['quant_method'],
        honk_head_bits=6, honk_vision_bits=6,
        tokenizer_sha256=C.sha256_file(C.TOKDIR / 'tokenizer.json'),
        template_sha256=C.sha256_file(C.TOKDIR / 'chat_template.jinja'),
        disk_free_gib=C.disk_free_gib(),
        timestamp=time.strftime('%Y-%m-%dT%H:%M:%S'),
    )
    C.append(out, rec)
    print('STEP0 META138 DONE', rec['honk_text_ceilings'], flush=True)


if __name__ == '__main__':
    main()
