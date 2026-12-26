// egzer0 exp152: zero-VRAM C++ rolling suffix matcher for universal lookup (C ABI).
#include <cstdint>
#include <cstring>
#include <vector>
#include <unordered_map>
#include <algorithm>
using std::vector;
struct Matcher {
    vector<int> sizes;
    int keep;
    vector<int> seq;
    vector<std::unordered_map<uint64_t, vector<int>>> idx;
};
static inline uint64_t hash_tok(uint64_t h, int t) {
    h ^= (uint64_t)(uint32_t)t + 0x9e3779b97f4a7c15ULL + (h<<6) + (h>>2);
    return h;
}
static uint64_t hkey(const vector<int>& v, int start, int n) {
    uint64_t h = 1469598103934665603ULL;
    for (int i=0;i<n;i++) h = (h ^ (uint64_t)(uint32_t)v[start+i]) * 1099511628211ULL;
    return h;
}
extern "C" {
void* lookup_new(const int* sizes, int nsizes, int keep) {
    Matcher* m = new Matcher();
    for (int i=0;i<nsizes;i++) if (sizes[i]>0) m->sizes.push_back(sizes[i]);
    std::sort(m->sizes.begin(), m->sizes.end(), std::greater<int>());
    m->keep = std::max(1, keep);
    m->idx.resize(m->sizes.size());
    return (void*)m;
}
void lookup_free(void* p) { delete (Matcher*)p; }
static void insert_pos(Matcher* m, int pos) {
    int nseq = (int)m->seq.size();
    for (size_t si=0; si<m->sizes.size(); si++) {
        int n = m->sizes[si];
        int s = pos - n + 1;
        if (s < 0) continue;
        uint64_t k = hkey(m->seq, s, n);
        auto &d = m->idx[si][k];
        if (d.empty() || d.back() != s) {
            d.push_back(s);
            if ((int)d.size() > m->keep) d.erase(d.begin());
        }
    }
}
void lookup_reset(void* p, const int* toks, int n) {
    Matcher* m = (Matcher*)p;
    m->seq.assign(toks, toks + n);
    for (auto &h : m->idx) h.clear();
    for (int i=0;i<n;i++) insert_pos(m, i);
}
void lookup_append(void* p, const int* toks, int n) {
    Matcher* m = (Matcher*)p;
    for (int i=0;i<n;i++) { m->seq.push_back(toks[i]); insert_pos(m, (int)m->seq.size()-1); }
}
int lookup_query(void* p, const int* ctx, int nctx, int k, int* out, int* matched_len) {
    Matcher* m = (Matcher*)p;
    int nseq = (int)m->seq.size();
    for (size_t si=0; si<m->sizes.size(); si++) {
        int n = m->sizes[si];
        if (nctx < n) continue;
        uint64_t kk = hkey(vector<int>(ctx, ctx+nctx), nctx-n, n);
        auto it = m->idx[si].find(kk);
        if (it == m->idx[si].end()) continue;
        const auto &d = it->second;
        for (auto rit = d.rbegin(); rit != d.rend(); ++rit) {
            int s = *rit;
            int c0 = s + n;
            if (c0 >= nseq) continue;
            bool ok = true;
            for (int j=0;j<n;j++) if (m->seq[s+j] != ctx[nctx-n+j]) { ok=false; break; }
            if (!ok) continue;
            int avail = nseq - c0;
            int take = std::min(k, avail);
            if (take <= 0) continue;
            for (int j=0;j<take;j++) out[j] = m->seq[c0+j];
            if (matched_len) *matched_len = n;
            return take;
        }
    }
    if (matched_len) *matched_len = 0;
    return 0;
}
int lookup_seq_len(void* p) { return (int)((Matcher*)p)->seq.size(); }
}
