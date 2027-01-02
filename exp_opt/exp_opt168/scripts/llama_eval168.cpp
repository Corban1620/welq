// Score a GGUF model against frozen teacher fp16 logprobs (npy) via libllama.
// Usage: llama_eval168 tasks.tsv n_ctx
// tasks.tsv first line MODEL\tpath, then:
//   idx \t teacher_npy \t row_base \t out_tok \t tokens_csv \t preds_csv
#include "llama.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>
#include <sstream>
#include <fstream>
#include <iostream>

static std::vector<int> parse_ints(const std::string &s) {
    std::vector<int> v; std::string x; std::stringstream ss(s);
    while (std::getline(ss, x, ',')) { if (!x.empty()) v.push_back(std::stoi(x)); }
    return v;
}
struct NpyInfo { int64_t data_off; int64_t rows; int64_t cols; };
static NpyInfo parse_npy_header(FILE *f) {
    unsigned char magic[8]; if (fread(magic,1,8,f)!=8) { fprintf(stderr,"bad npy\n"); exit(3); }
    unsigned char hl2[2];
    int major = magic[6];
    if (major == 1) { fread(hl2,1,2,f); }
    else { unsigned char hl4[4]; fread(hl4,1,4,f); hl2[0]=hl4[0]; hl2[1]=hl4[1]; }
    int hl = hl2[0] + (hl2[1]<<8);
    std::string hdr(hl, '\0'); fread(&hdr[0],1,hl,f);
    int64_t data_off = (major==1 ? 10 : 12) + hl;
    size_t p = hdr.find("'shape'"); if (p==std::string::npos) { fprintf(stderr,"no shape\n"); exit(3); }
    size_t lp = hdr.find('(', p); size_t rp = hdr.find(')', lp);
    std::string s = hdr.substr(lp+1, rp-lp-1);
    for (auto &c : s) if (c==',') c=' ';
    for (auto &c : s) if (c==',' ) c=' ';
    std::stringstream ss(s); std::vector<int64_t> dims; int64_t v=0;
    while (ss >> v) dims.push_back(v);
    if (dims.empty()) { fprintf(stderr,"bad shape\n"); exit(3); }
    int64_t cols = dims.back(); int64_t rows = 1;
    for (size_t i=0;i+1<dims.size();++i) rows *= dims[i];
    return {data_off, rows, cols};
}

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr,"usage: %s tasks.tsv n_ctx\n", argv[0]); return 2; }
    int n_ctx = atoi(argv[2]);
    llama_backend_init();
    std::ifstream fin(argv[1]);
    std::string line; std::vector<std::string> lines;
    while (std::getline(fin, line)) if (!line.empty()) lines.push_back(line);
    if (lines.empty() || lines[0].rfind("MODEL\t",0)!=0) { fprintf(stderr,"bad tasks\n"); return 2; }
    std::string model_path = lines[0].substr(6);
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = -1; mp.use_mmap = true;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mp);
    if (!model) { fprintf(stderr,"model load failed\n"); return 1; }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    int n_vocab = llama_vocab_n_tokens(vocab);
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = n_ctx; cp.n_batch = 256; cp.n_ubatch = 256;
    cp.n_threads = 8; cp.n_threads_batch = 8; cp.n_seq_max = 1;
    cp.offload_kqv = true; cp.no_perf = true;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { fprintf(stderr,"ctx init failed\n"); return 1; }
    fprintf(stderr, "loaded n_vocab=%d\n", n_vocab);
    std::vector<float> qrow(n_vocab), trow(n_vocab);
    std::vector<_Float16> t16(n_vocab);
    for (size_t li = 1; li < lines.size(); ++li) {
        std::vector<std::string> fld; { std::stringstream ss(lines[li]); std::string x;
            while (std::getline(ss, x, '\t')) fld.push_back(x); }
        if (fld.size() < 6) { fprintf(stderr,"bad task %zu\n", li); return 2; }
        std::string idx_s=fld[0], tnpy=fld[1], rowbase_s=fld[2], outtok=fld[3], toks=fld[4], preds=fld[5];
        int64_t row_base = atoll(rowbase_s.c_str());
        auto tokv = parse_ints(toks); auto predv = parse_ints(preds);
        int n = (int)tokv.size();
        if (n > n_ctx) { fprintf(stderr,"len %d > n_ctx\n", n); return 1; }
        // Chunked prefill with KV cache: <=256 tokens per decode and only <=256 output rows.
        FILE * tf = fopen(tnpy.c_str(), "rb");
        if (!tf) { fprintf(stderr,"teacher open fail %s\n", tnpy.c_str()); return 1; }
        NpyInfo ni = parse_npy_header(tf);
        if (ni.cols != n_vocab) { fprintf(stderr,"vocab mismatch %lld vs %d\n", (long long)ni.cols, n_vocab); return 1; }
        FILE * of = fopen(outtok.c_str(), "wb");
        if (!of) { fprintf(stderr,"out open fail %s\n", outtok.c_str()); return 1; }
        llama_memory_clear(llama_get_memory(ctx), true);
        size_t nout = predv.size();
        double sum_kl = 0.0, sum_nt = 0.0, sum_nq = 0.0; long long top1 = 0;
        int pidx = 0;
        for (int s0 = 0; s0 < n; s0 += 256) {
            int e0 = s0 + 256; if (e0 > n) e0 = n;
            int chunk_n = e0 - s0;
            llama_batch batch = llama_batch_init(chunk_n, 0, 1);
            batch.n_tokens = chunk_n;
            int nflag = 0;
            std::vector<int> flag_r;
            for (int i = 0; i < chunk_n; ++i) {
                int pos = s0 + i;
                batch.token[i] = tokv[pos];
                batch.pos[i] = pos;
                batch.n_seq_id[i] = 1;
                batch.seq_id[i][0] = 0;
                bool isp = false;
                while (pidx < (int)nout && predv[pidx] == pos) { isp = true; break; }
                if (pidx < (int)nout && predv[pidx] < pos) { fprintf(stderr,"preds not ascending\n"); return 1; }
                if (isp) { batch.logits[i] = 1; nflag++; flag_r.push_back(pidx); }
                else batch.logits[i] = 0;
                if (isp) pidx++;
            }
            if (llama_decode(ctx, batch) != 0) { fprintf(stderr,"decode failed task %zu chunk %d\n", li, s0); return 1; }
            llama_batch_free(batch);
            if (nflag > 0) {
                float * logits = llama_get_logits(ctx);
                for (int oi = 0; oi < nflag; ++oi) {
                    int r = flag_r[oi];
                    float * src = logits + (size_t)oi * n_vocab;
                    int64_t off = ni.data_off + (row_base + (int64_t)r) * ni.cols * 2;
                    if (fseek(tf, off, SEEK_SET) != 0) { fprintf(stderr,"seek fail\n"); return 1; }
                    if (fread(t16.data(), 2, n_vocab, tf) != (size_t)n_vocab) { fprintf(stderr,"fread fail\n"); return 1; }
                    int t_top=0; float t_best=-1e30f;
                    for (int v=0; v<n_vocab; ++v) { float tv=(float)t16[v]; trow[v]=tv; if (tv>t_best){t_best=tv;t_top=v;} }
                    int q_top=0; float q_best=-1e30f;
                    for (int v=0; v<n_vocab; ++v) { float qv=src[v]; if (qv>q_best){q_best=qv;q_top=v;} }
                    double mx=q_best; double sm=0.0;
                    for (int v=0; v<n_vocab; ++v) sm += exp((double)src[v] - mx);
                    double lse = mx + log(sm);
                    for (int v=0; v<n_vocab; ++v) qrow[v] = (float)((double)src[v] - lse);
                    double kl = 0.0;
                    for (int v=0; v<n_vocab; ++v) {
                        double tv = (double)trow[v];
                        kl += exp(tv) * (tv - (double)qrow[v]);
                    }
                    int p = predv[r];
                    int tgt = (p+1 < n) ? tokv[p+1] : 0;
                    double nt = -(double)trow[tgt], nq = -(double)qrow[tgt];
                    sum_kl += kl; sum_nt += nt; sum_nq += nq; if (q_top==t_top) top1++;
                    struct Rec { int32_t pos; float kl; int32_t target; int32_t t_top; int32_t q_top; } rec;
                    rec.pos=p; rec.kl=(float)kl; rec.target=tgt; rec.t_top=t_top; rec.q_top=q_top;
                    fwrite(&rec, sizeof(rec), 1, of);
                }
            }
        }
        if (pidx != (int)nout) { fprintf(stderr,"preds not covered %d/%zu\n", pidx, nout); return 1; }
        fclose(of); fclose(tf);
        printf("{\"idx\":%s,\"n\":%zu,\"sum_kl\":%.9g,\"top1\":%lld,\"sum_nll_t\":%.9g,\"sum_nll_q\":%.9g}\n",
               idx_s.c_str(), nout, sum_kl, top1, sum_nt, sum_nq);
        fflush(stdout);
    }
    llama_free(ctx); llama_model_free(model);
    return 0;
}
