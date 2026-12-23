// src/models/mistral5/tp2_parity.cpp - End-to-end 1-GPU vs --gpu-mode tensor parity check for Mistral 5.
// Verifies:
//   1) Single-token parity (1 GPU vs tensor mode: cosine >= 0.9999, max_abs <= 0.25, KL <= 0.01).
//   2) Frozen-tier 1 GPU vs tensor mode distribution and logit parity across conv, struct, prose and pp16384 using
//      matched GPU/CPU expert residency (top_k experts/layer by default, isolating tensor-mode math from tier-size
//      differences), plus exact greedy identity for --spec 4 against --spec 0 (full and split 32-row windows).
//   3) Live tier (dynamic promotion) tensor-mode stability at --max-context 65536 --kv int8 --spec 4, including the
//      lazy full-logit re-gather (copy_logits / row_logprobs after a greedy step) and CUDA graph replay.
//   4) Pictures (a pack with an image encoder): a prompt given as its tokens' embedding rows, whole, after some text or as
//      pictures between its text in one read, answers as its tokens read in the same parts: the same bits in decode
//      windows, within the 16K prompt bounds of (2) in the prompt path, whose sums add in no fixed order. Both cards
//      encode a picture to the same bits, and the room the encoder borrowed is back with the experts once a window
//      decodes. With live promotion the answer depends on where the experts are by then, so the reference there is a
//      second start given the same requests, its tokens and no picture encoded.
// Usage: mistral5_tp2_parity <model.basalt> [--quick] [--link auto|p2p|host] [--tier-vram N].
// Exits 77 (skip) without two GPUs or a model path.
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/platform/file.hpp"
#include "models/mistral5/model.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace basalt::models::mistral5 {
std::unique_ptr<model::ModelAdapter> make_adapter();
}

namespace {

namespace bm = basalt::model;
namespace bk = basalt::kernels;
namespace bp = basalt::program;
namespace m5 = basalt::models::mistral5;

constexpr int kSkipCode = 77;

std::vector<int32_t> read_ids(const std::string& path) {
    std::ifstream f(path);
    if (!f) return {};
    std::string line;
    std::getline(f, line);
    std::vector<int32_t> out;
    std::stringstream ss(line);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) out.push_back(std::stoi(tok));
    }
    return out;
}

struct FixtureResult {
    std::string name;
    std::vector<float> logits0;
    std::vector<float> logits1;
    std::vector<int32_t> tokens;
};

struct ParityStats {
    double max_abs = 0.0;
    double cosine = 0.0;
    double kl_div = 0.0;
    double r_margin = 0.0;
    double g_margin = 0.0;
    int r_top1 = -1;
    int r_top2 = -1;
    int g_top1 = -1;
    int g_top2 = -1;
    int top1_match = 0;
    bool g_top1_in_ref_top4 = false;
    int top8_overlap = 0;
    int tok_matches = 0;
    int tok_total = 0;
    int nan_count = 0;
};

ParityStats compare_fixture(const FixtureResult& ref, const FixtureResult& got) {
    ParityStats st;
    double dot = 0.0, na = 0.0, nb = 0.0;
    int r_arg = 0, g_arg = 0;
    float r_max = -1e30f, g_max = -1e30f;
    const size_t n = std::min(ref.logits0.size(), got.logits0.size());
    for (size_t i = 0; i < n; ++i) {
        const double a = ref.logits0[i];
        const double b = got.logits0[i];
        if (!std::isfinite(a) || !std::isfinite(b)) { ++st.nan_count; continue; }
        st.max_abs = std::max(st.max_abs, std::abs(a - b));
        dot += a * b;
        na += a * a;
        nb += b * b;
        if (ref.logits0[i] > r_max) { r_max = ref.logits0[i]; r_arg = (int) i; }
        if (got.logits0[i] > g_max) { g_max = got.logits0[i]; g_arg = (int) i; }
    }
    st.cosine = (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
    st.top1_match = (r_arg == g_arg) ? 1 : 0;
    if (n > 0 && st.nan_count == 0) {
        double zr = 0.0, zg = 0.0;
        for (size_t i = 0; i < n; ++i) {
            zr += std::exp((double) ref.logits0[i] - (double) r_max);
            zg += std::exp((double) got.logits0[i] - (double) g_max);
        }
        const double lzr = std::log(zr), lzg = std::log(zg);
        double kl = 0.0;
        for (size_t i = 0; i < n; ++i) {
            const double lpr = (double) ref.logits0[i] - (double) r_max - lzr;
            const double lpg = (double) got.logits0[i] - (double) g_max - lzg;
            const double pr = std::exp(lpr);
            if (pr > 0.0) kl += pr * (lpr - lpg);
        }
        st.kl_div = std::max(0.0, kl);
        auto top8 = [&](const std::vector<float>& v) {
            std::vector<std::pair<float, int>> t(8, {-1e30f, -1});
            for (size_t i = 0; i < n; ++i) {
                if (v[i] > t.back().first) {
                    t.back() = {v[i], (int) i};
                    for (int j = 7; j > 0 && t[(size_t) j].first > t[(size_t) (j - 1)].first; --j)
                        std::swap(t[(size_t) j], t[(size_t) (j - 1)]);
                }
            }
            return t;
        };
        const auto rt = top8(ref.logits0), gt = top8(got.logits0);
        st.r_top1 = rt[0].second;
        st.r_top2 = rt[1].second;
        st.r_margin = (double) rt[0].first - (double) rt[1].first;
        st.g_top1 = gt[0].second;
        st.g_top2 = gt[1].second;
        st.g_margin = (double) gt[0].first - (double) gt[1].first;
        for (int j = 0; j < 4; ++j)
            if (rt[(size_t) j].second >= 0 && rt[(size_t) j].second == st.g_top1) st.g_top1_in_ref_top4 = true;
        for (const auto& a : rt)
            for (const auto& b : gt)
                if (a.second >= 0 && a.second == b.second) { ++st.top8_overlap; break; }
    }
    const size_t nt = std::min(ref.tokens.size(), got.tokens.size());
    st.tok_total = (int) nt;
    for (size_t i = 0; i < nt; ++i)
        if (ref.tokens[i] == got.tokens[i]) ++st.tok_matches;
    return st;
}

bool run_fixture_plain(bm::ModelSession& sess, int64_t n_vocab, const std::string& name,
                       const std::vector<int32_t>& prompt, int n_gen, bool check_lazy_regather,
                       FixtureResult& out) {
    out.name = name;
    out.logits0.assign((size_t) n_vocab, 0.0f);
    out.tokens.clear();
    sess.kv_trim(0);

    const int64_t pf_n = (int64_t) prompt.size() - 1;
    if (pf_n > 0) {
        bm::PrefillRequest pr;
        pr.tokens = prompt.data();
        pr.n_tokens = (int) pf_n;
        pr.pos = 0;
        bm::Result r = sess.prefill_chunk(pr);
        if (!r.ok()) {
            std::printf("[%s] prefill_chunk failed: %s\n", name.c_str(), r.message.c_str());
            return false;
        }
    }

    bk::SamplerParams sp;
    sp.greedy = true;
    sp.temperature = 0.0f;
    sp.seed = 1;

    int32_t cur = prompt.back();
    int64_t pos = pf_n;
    for (int step = 0; step < n_gen; ++step) {
        int32_t next = -1;
        bm::DecodeRequest dr;
        dr.tokens = &cur;
        dr.n_tokens = 1;
        dr.pos = pos;
        dr.next_token = &next;
        // On step 1 with check_lazy_regather, pass sampling = nullptr to also test the null -> greedy fallback.
        dr.sampling = (check_lazy_regather && step == 1) ? nullptr : &sp;
        if (step == 0) dr.logits = out.logits0.data();
        bm::Result r = sess.decode_window(dr);
        if (!r.ok()) {
            std::printf("[%s] decode step %d failed: %s\n", name.c_str(), step, r.message.c_str());
            return false;
        }
        // On step 1 (greedy fast path, draft-only logits kept), verify the lazy full-logit re-gather and resample_row.
        if (check_lazy_regather && step == 1) {
            std::vector<float> lazy_logits((size_t) n_vocab, 0.0f);
            bm::Result cr = sess.copy_logits(0, lazy_logits.data());
            if (!cr.ok()) {
                std::printf("[%s] lazy copy_logits failed: %s\n", name.c_str(), cr.message.c_str());
                return false;
            }
            out.logits1 = lazy_logits;
            int best_id = 0;
            float best_val = -1e30f;
            for (int64_t v = 0; v < n_vocab; ++v) {
                if (lazy_logits[(size_t) v] > best_val) {
                    best_val = lazy_logits[(size_t) v];
                    best_id = (int) v;
                }
            }
            if (best_id != next) {
                std::printf("[%s] lazy copy_logits argmax %d != greedy pick %d\n", name.c_str(), best_id, next);
                return false;
            }
            float lp[bk::kLogprobStride] = {};
            bm::Result lr = sess.row_logprobs(0, 1, &next, 0, lp);
            if (!lr.ok() || !std::isfinite(lp[0])) {
                std::printf("[%s] lazy row_logprobs failed: %s\n", name.c_str(), lr.message.c_str());
                return false;
            }
            int32_t resampled = -1;
            bm::Result rr = sess.resample_row(0, nullptr, 0, resampled);
            if (!rr.ok() || resampled != next) {
                std::printf("[%s] resample_row(null sampling) got %d != greedy %d (%s)\n",
                             name.c_str(), resampled, next, rr.message.c_str());
                return false;
            }
        }
        out.tokens.push_back(next);
        cur = next;
        ++pos;
    }
    return true;
}

bool run_fixture_spec(bm::ModelSession& sess, const std::string& name, const std::vector<int32_t>& prompt,
                      int n_gen, int spec_n, std::vector<int32_t>& out_tokens,
                      std::vector<float>* verify_logits0 = nullptr, int64_t n_vocab = 0) {
    out_tokens.clear();
    sess.kv_trim(0);
    const int64_t pf_n = (int64_t) prompt.size() - 1;
    if (pf_n > 0) {
        bm::PrefillRequest pr;
        pr.tokens = prompt.data();
        pr.n_tokens = (int) pf_n;
        pr.pos = 0;
        if (bm::Result r = sess.prefill_chunk(pr); !r.ok()) {
            std::printf("[%s spec] prefill failed: %s\n", name.c_str(), r.message.c_str());
            return false;
        }
    }

    bk::SamplerParams sp;
    sp.greedy = true;
    sp.temperature = 0.0f;
    sp.seed = 1;

    int32_t anchor = prompt.back();
    int64_t pos = pf_n;
    {
        int32_t first = -1;
        bm::DecodeRequest dr;
        dr.tokens = &anchor;
        dr.n_tokens = 1;
        dr.pos = pos;
        dr.next_token = &first;
        dr.sampling = &sp;
        if (bm::Result r = sess.decode_window(dr); !r.ok()) {
            std::printf("[%s spec] step 0 failed: %s\n", name.c_str(), r.message.c_str());
            return false;
        }
        out_tokens.push_back(first);
        anchor = first;
        ++pos;
    }

    const int max_drafts = std::min(spec_n - 1, m5::kMaxDrafts);
    while ((int) out_tokens.size() < n_gen) {
        const int want_d = std::min(max_drafts, n_gen - (int) out_tokens.size());
        if (bm::Result r = sess.draft_begin(anchor, pos, want_d); !r.ok()) {
            std::printf("[%s spec] draft_begin failed: %s\n", name.c_str(), r.message.c_str());
            return false;
        }
        int32_t d_ids[m5::kMaxDrafts] = {};
        float d_conf[m5::kMaxDrafts] = {};
        int got_d = 0;
        if (bm::Result r = sess.draft_end(d_ids, d_conf, want_d, got_d, {}); !r.ok()) {
            std::printf("[%s spec] draft_end failed: %s\n", name.c_str(), r.message.c_str());
            return false;
        }
        std::vector<int32_t> win;
        win.push_back(anchor);
        for (int i = 0; i < got_d; ++i) win.push_back(d_ids[i]);
        std::vector<int32_t> row_toks(win.size(), -1);
        bm::DecodeRequest dr;
        dr.tokens = win.data();
        dr.n_tokens = (int) win.size();
        dr.pos = pos;
        dr.row_tokens = row_toks.data();
        dr.sampling = &sp;
        if (bm::Result r = sess.decode_window(dr); !r.ok()) {
            std::printf("[%s spec] verify window failed: %s\n", name.c_str(), r.message.c_str());
            return false;
        }
        if (verify_logits0 && verify_logits0->empty() && n_vocab > 0) {
            verify_logits0->assign((size_t) n_vocab, 0.0f);
            if (bm::Result cr = sess.copy_logits(0, verify_logits0->data()); !cr.ok()) {
                std::printf("[%s spec] verify copy_logits failed: %s\n", name.c_str(), cr.message.c_str());
                return false;
            }
        }
        int accepted = 0;
        for (int i = 0; i < got_d; ++i) {
            if (row_toks[(size_t) i] == d_ids[i]) {
                out_tokens.push_back(d_ids[i]);
                ++accepted;
            } else {
                out_tokens.push_back(row_toks[(size_t) i]);
                anchor = row_toks[(size_t) i];
                pos += accepted + 1;
                accepted = -1;
                break;
            }
        }
        if (accepted >= 0) {
            if ((int) out_tokens.size() < n_gen) out_tokens.push_back(row_toks[(size_t) got_d]);
            anchor = row_toks[(size_t) got_d];
            pos += got_d + 1;
        }
    }
    out_tokens.resize((size_t) n_gen);
    return true;
}

// The prompt as picture rows (its tokens' embeddings, `lead` of them read as tokens first), then its last token's logits.
// `as_tokens` reads the rows' part as tokens too: the reference of the same two reads.
bool run_fixture_rows(bm::ModelSession& sess, const m5::Mistral5Model& m, const std::string& name,
                      const std::vector<int32_t>& prompt, int lead, FixtureResult& out, bool as_tokens = false) {
    const int E = m.geo().n_embd, n = (int) prompt.size() - 1;
    const uint16_t* table = m.embedding_host();
    std::vector<float> rows((size_t) (n - lead) * E);
    for (int i = lead; i < n; ++i)
        for (int j = 0; j < E; ++j) {
            const uint32_t u = (uint32_t) table[(size_t) prompt[(size_t) i] * E + j] << 16;
            std::memcpy(&rows[(size_t) (i - lead) * E + j], &u, 4);
        }
    out.name = name;
    out.logits0.assign((size_t) m.geo().n_vocab, 0.0f);
    out.tokens.clear();
    sess.kv_trim(0);
    bm::Result r;
    if (lead > 0) {
        bm::PrefillRequest pr;
        pr.tokens = prompt.data();
        pr.n_tokens = lead;
        r = sess.prefill_chunk(pr);
    }
    if (r.ok() && as_tokens) {
        bm::PrefillRequest pr;
        pr.tokens = prompt.data() + lead;
        pr.n_tokens = n - lead;
        pr.pos = lead;
        r = sess.prefill_chunk(pr);
    } else if (r.ok()) {
        r = sess.prefill_embeddings(rows.data(), n - lead, lead, {});
    }
    if (r.ok()) {
        bk::SamplerParams sp;
        sp.greedy = true;
        sp.temperature = 0.0f;
        sp.seed = 1;
        int32_t next = -1;
        bm::DecodeRequest dr;
        dr.tokens = &prompt.back();
        dr.n_tokens = 1;
        dr.pos = n;
        dr.next_token = &next;
        dr.sampling = &sp;
        dr.logits = out.logits0.data();
        r = sess.decode_window(dr);
        out.tokens.push_back(next);
    }
    if (!r.ok()) std::printf("[%s rows] failed: %s\n", name.c_str(), r.message.c_str());
    return r.ok();
}

// The prompt in one read, the rows [a, b) of each of `parts` as pictures (their tokens' embeddings under [IMG] tokens), then
// its last token's logits.
bool run_fixture_mixed(bm::ModelSession& sess, const m5::Mistral5Model& m, const std::string& name,
                       const std::vector<int32_t>& prompt, const std::vector<std::pair<int, int>>& parts, FixtureResult& out) {
    const int E = m.geo().n_embd, n = (int) prompt.size() - 1;
    const uint16_t* table = m.embedding_host();
    std::vector<int32_t> ids = prompt;
    std::vector<std::vector<float>> rows;
    std::vector<bm::PrefillImageSpan> spans;
    for (const auto& [a, b] : parts) {
        std::vector<float>& x = rows.emplace_back((size_t) (b - a) * E);
        for (int i = a; i < b; ++i) {
            for (int j = 0; j < E; ++j) {
                const uint32_t u = (uint32_t) table[(size_t) prompt[(size_t) i] * E + j] << 16;
                std::memcpy(&x[(size_t) (i - a) * E + j], &u, 4);
            }
            ids[(size_t) i] = m.geo().img_token;
        }
        spans.push_back({a, x.data(), b - a, {}});
    }
    out.name = name;
    out.logits0.assign((size_t) m.geo().n_vocab, 0.0f);
    out.tokens.clear();
    sess.kv_trim(0);
    bm::PrefillRequest pr;
    pr.tokens = ids.data(), pr.n_tokens = n;
    pr.images = spans.data(), pr.n_images = (int) spans.size();
    bm::Result r = sess.prefill_mixed_images() ? sess.prefill_chunk(pr)
                                               : bm::Result{bm::Status::Error, "the session does not read text and pictures together"};
    if (r.ok()) {
        bk::SamplerParams sp;
        sp.greedy = true;
        sp.temperature = 0.0f;
        sp.seed = 1;
        int32_t next = -1;
        bm::DecodeRequest dr;
        dr.tokens = &prompt.back();
        dr.n_tokens = 1;
        dr.pos = n;
        dr.next_token = &next;
        dr.sampling = &sp;
        dr.logits = out.logits0.data();
        r = sess.decode_window(dr);
        out.tokens.push_back(next);
    }
    if (!r.ok()) std::printf("[%s mixed] failed: %s\n", name.c_str(), r.message.c_str());
    return r.ok();
}

// A w x h picture as a 24-bit BMP file.
std::vector<uint8_t> synth_bmp(int w, int h, int seed) {
    const uint32_t line = (uint32_t) (w * 3 + 3) / 4 * 4, size = 54 + line * (uint32_t) h;
    std::vector<uint8_t> f(size, 0);
    const auto put = [&](size_t at, uint32_t v, int n) { for (int i = 0; i < n; ++i) f[at + (size_t) i] = (uint8_t) (v >> (8 * i)); };
    f[0] = 'B', f[1] = 'M';
    put(2, size, 4), put(10, 54, 4), put(14, 40, 4), put(18, (uint32_t) w, 4), put(22, (uint32_t) h, 4), put(26, 1, 2), put(28, 24, 2);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
            for (int c = 0; c < 3; ++c)
                f[54 + (size_t) y * line + (size_t) x * 3 + (size_t) c] = (uint8_t) ((x * (7 + c) + y * (3 + seed) + x * y / (50 + 10 * c)) % 256);
    return f;
}

// Two pictures alone on the main card, then both at once each way round: the same bits from either card. `ms` the times
// of the two alone and of the first pair. The encoder's buffers go back as they do after a request's last picture.
bool check_encode(bm::ModelSession& sess, bool& same, double (&ms)[2]) {
    const std::vector<uint8_t> file[2] = {synth_bmp(1316, 1080, 1), synth_bmp(1316, 1080, 4)};
    std::vector<float> alone[2];
    same = true;
    const auto since = [](std::chrono::steady_clock::time_point t) {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
    };
    bm::Result r;
    for (int warm = 1; warm >= 0 && r.ok(); --warm) {   // the first pictures load the kernels
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 2 && r.ok(); ++i) {
            int n = 0;
            bm::ImageGrid grid;
            r = sess.encode_image(file[i].data(), file[i].size(), alone[i], n, grid);
        }
        ms[0] = since(t0);
    }
    for (int turn = 0; turn < 3 && r.ok(); ++turn) {
        bm::ModelSession::ImageRead reads[2];
        for (int i = 0; i < 2; ++i) reads[i].data = file[(i + turn) % 2].data(), reads[i].bytes = file[(i + turn) % 2].size();
        const auto t0 = std::chrono::steady_clock::now();
        r = sess.encode_images(reads, 2);
        ms[1] = since(t0);
        for (int i = 0; i < 2 && r.ok(); ++i) same = same && reads[i].rows == alone[(i + turn) % 2];
    }
    sess.images_done();
    if (!r.ok()) std::printf("[pictures] encode failed: %s\n", r.message.c_str());
    return r.ok();
}

bool run_fixture_spec32(bm::ModelSession& sess, int64_t n_vocab, const std::string& name,
                        const std::vector<int32_t>& prompt, const std::vector<int32_t>& ref_tokens,
                        std::vector<int32_t>& out_full, std::vector<int32_t>& out_part) {
    out_full.clear();
    out_part.clear();
    const int n_gen = (int) ref_tokens.size();
    const int64_t pf_n = (int64_t) prompt.size() - 1;
    auto prefill_fresh = [&]() -> bool {
        sess.kv_trim(0);
        if (pf_n <= 0) return true;
        bm::PrefillRequest pr;
        pr.tokens = prompt.data();
        pr.n_tokens = (int) pf_n;
        pr.pos = 0;
        if (bm::Result r = sess.prefill_chunk(pr); !r.ok()) {
            std::printf("[%s spec32] prefill failed: %s\n", name.c_str(), r.message.c_str());
            return false;
        }
        return true;
    };
    bk::SamplerParams sp;
    sp.greedy = true;
    sp.temperature = 0.0f;
    sp.seed = 1;

    // (A) Full 32-row verify window + lazy regather/logprobs/resample on row 31 (pick and logit offsets at capacity).
    if (!prefill_fresh()) return false;
    std::vector<int32_t> win(m5::kSoloRows, 1), row_toks(m5::kSoloRows, -1);
    win[0] = prompt.back();
    for (int i = 1; i < m5::kSoloRows && i - 1 < n_gen; ++i) win[(size_t) i] = ref_tokens[(size_t) (i - 1)];
    {
        bm::DecodeRequest dr;
        dr.tokens = win.data();
        dr.n_tokens = m5::kSoloRows;
        dr.pos = pf_n;
        dr.row_tokens = row_toks.data();
        dr.sampling = &sp;
        if (bm::Result r = sess.decode_window(dr); !r.ok()) {
            std::printf("[%s spec32 full] decode_window(32) failed: %s\n", name.c_str(), r.message.c_str());
            return false;
        }
        const int last = m5::kSoloRows - 1;
        std::vector<float> l31((size_t) n_vocab, 0.0f);
        if (bm::Result r = sess.copy_logits(last, l31.data()); !r.ok()) {
            std::printf("[%s spec32 full] copy_logits(31) failed: %s\n", name.c_str(), r.message.c_str());
            return false;
        }
        int best_id = 0;
        for (int64_t v = 1; v < n_vocab; ++v)
            if (l31[(size_t) v] > l31[(size_t) best_id]) best_id = (int) v;
        if (best_id != row_toks[(size_t) last]) {
            std::printf("[%s spec32 full] row 31 argmax %d != pick %d\n", name.c_str(), best_id, row_toks[(size_t) last]);
            return false;
        }
        float lp[bk::kLogprobStride] = {};
        if (bm::Result r = sess.row_logprobs(last, 1, &row_toks[(size_t) last], 0, lp); !r.ok() || !std::isfinite(lp[0])) {
            std::printf("[%s spec32 full] row_logprobs(31) failed: %s\n", name.c_str(), r.message.c_str());
            return false;
        }
        int32_t resampled = -1;
        if (bm::Result r = sess.resample_row(last, nullptr, nullptr, resampled); !r.ok() || resampled != row_toks[(size_t) last]) {
            std::printf("[%s spec32 full] resample_row(31) got %d != %d\n", name.c_str(), resampled, row_toks[(size_t) last]);
            return false;
        }
        out_full.assign(row_toks.begin(), row_toks.begin() + std::min(n_gen, m5::kSoloRows));
    }

    // (B) Partial-match 32-row window settling at kept = 19 (> 16), followed by a second window verifying the rest.
    if (!prefill_fresh()) return false;
    const int cut = std::min(19, std::max(1, n_gen - 1));
    win.assign(m5::kSoloRows, 1);
    win[0] = prompt.back();
    for (int i = 1; i < cut; ++i) win[(size_t) i] = ref_tokens[(size_t) (i - 1)];
    win[(size_t) cut] = (ref_tokens[(size_t) (cut - 1)] + 1) % (int) n_vocab;   // force mismatch at draft cut - 1
    row_toks.assign(m5::kSoloRows, -1);
    {
        bm::DecodeRequest dr;
        dr.tokens = win.data();
        dr.n_tokens = m5::kSoloRows;
        dr.pos = pf_n;
        dr.row_tokens = row_toks.data();
        dr.sampling = &sp;
        if (bm::Result r = sess.decode_window(dr); !r.ok()) {
            std::printf("[%s spec32 part1] decode_window(32) failed: %s\n", name.c_str(), r.message.c_str());
            return false;
        }
        out_part.insert(out_part.end(), row_toks.begin(), row_toks.begin() + cut);
    }
    const int rem = n_gen - cut;
    if (rem > 0) {
        std::vector<int32_t> win2((size_t) rem, 1), rt2((size_t) rem, -1);
        win2[0] = ref_tokens[(size_t) (cut - 1)];
        for (int i = 1; i < rem; ++i) win2[(size_t) i] = ref_tokens[(size_t) (cut - 1 + i)];
        bm::DecodeRequest dr;
        dr.tokens = win2.data();
        dr.n_tokens = rem;
        dr.pos = pf_n + cut;
        dr.row_tokens = rt2.data();
        dr.sampling = &sp;
        if (bm::Result r = sess.decode_window(dr); !r.ok()) {
            std::printf("[%s spec32 part2] decode_window(%d) failed: %s\n", name.c_str(), rem, r.message.c_str());
            return false;
        }
        out_part.insert(out_part.end(), rt2.begin(), rt2.end());
    }
    return true;
}

bm::LoadRequest make_req(const std::string& model_path, const std::string& profile_path,
                         bool tensor, int spec, bool frozen, int tier_vram = -1, bool vision = false) {
    bm::LoadRequest req;
    req.vision = vision;
    req.paths = {model_path};
    req.kv = "int8";
    req.max_context = 65536;
    req.spec = spec;
    req.sessions = 1;
    req.expert_profile = profile_path;
    req.diag_tier_frozen = frozen;
    req.diag_tier_vram = tier_vram;
    if (tensor) {
        req.gpus.mode = bp::GpuMode::Tensor;
        bm::GpuCards::Card c0, c1;
        c0.device = 0; c0.index = 0; c0.label = "GPU 0";
        c1.device = 1; c1.index = 1; c1.label = "GPU 1";
        req.gpus.cards = {c0, c1};
    } else {
        req.gpus.mode = bp::GpuMode::One;
        bm::GpuCards::Card c0;
        c0.device = 0; c0.index = 0; c0.label = "GPU 0";
        req.gpus.cards = {c0};
    }
    return req;
}

}  // namespace

int main(int argc, char** argv) {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev < 2) {
        std::printf("mistral5_tp2_parity: SKIP (< 2 CUDA GPUs)\n");
        return kSkipCode;
    }

    std::string model_path;
    std::string link_mode;
    bool quick = false;
    bool tier_vram_given = false;
    int tier_vram = -1;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--quick") quick = true;
        else if (arg == "--link" && i + 1 < argc) link_mode = argv[++i];
        else if (arg == "--tier-vram" && i + 1 < argc) { tier_vram = std::atoi(argv[++i]); tier_vram_given = true; }
        else model_path = arg;
    }
    if (!link_mode.empty() && link_mode != "auto") m5::tensor_link_mode() = link_mode;
    uint64_t msize = 0;
    if (model_path.empty() || !basalt::platform::file_size(model_path, msize)) {
        std::printf("mistral5_tp2_parity: SKIP (model not found at %s)\n", model_path.c_str());
        return kSkipCode;
    }
    bool vision = false;
    {
        m5::Pack meta;
        std::string perr;
        vision = m5::open_pack(model_path, meta, perr) && meta.geo.vision;
    }
    if (!tier_vram_given) {
        // Default Pass 1 and Pass 2 to top_k experts/layer: both 1-GPU ExpertTier (floor == per_layer == top_k) and
        // TpExpertStore (fixed split across both ranks) then place the exact same top_k ranked experts per layer on
        // GPU and the rest on CPU, isolating tensor-mode math from tier-size differences across VRAM sizes and CPUs.
        m5::Pack meta;
        std::string perr;
        if (m5::open_pack(model_path, meta, perr) && meta.geo.n_used > 0) tier_vram = meta.geo.n_used;
    }

    std::string root = basalt::platform::install_root();
    if (root.empty()) root = ".";
    const std::string bench_dir = root + "/data/bench/mistral5";
    std::string profile_path = root + "/data/profiles/mistral5-72x512.prof";
    uint64_t psize = 0;
    if (!basalt::platform::file_size(profile_path, psize)) profile_path.clear();

    const std::vector<int32_t> conv_ids = read_ids(bench_dir + "/conv.ids");
    const std::vector<int32_t> struct_ids = read_ids(bench_dir + "/struct.ids");
    const std::vector<int32_t> prose_ids = read_ids(bench_dir + "/prose.ids");
    std::vector<int32_t> pf_src = read_ids(bench_dir + "/prefill.ids");
    if (conv_ids.empty() || struct_ids.empty() || prose_ids.empty() || pf_src.empty()) {
        std::printf("mistral5_tp2_parity: missing fixtures in %s\n", bench_dir.c_str());
        return 1;
    }
    std::vector<int32_t> pp16k;
    pp16k.reserve(16384);
    while (pp16k.size() < 16384) {
        const size_t take = std::min(pf_src.size(), 16384 - pp16k.size());
        pp16k.insert(pp16k.end(), pf_src.begin(), pf_src.begin() + (std::ptrdiff_t) take);
    }

    const int n_gen_short = quick ? 16 : 32;
    const int n_gen_pp = quick ? 8 : 16;
    const std::vector<int32_t> one_tok = {1};

    auto adapter = m5::make_adapter();
    int64_t n_vocab = 0;
    FixtureResult ref_one, tp_one;
    std::vector<FixtureResult> ref_res(4);
    std::vector<FixtureResult> tp_frozen(4);
    std::vector<int32_t> spec_conv, spec_struct, spec_prose, spec32_full, spec32_part;
    std::vector<FixtureResult> tp_live(4);
    std::vector<int32_t> live_spec_conv;
    std::vector<float> live_spec_logits1;
    FixtureResult rows_short, rows_long, rows_split, rows_live, split_frozen, split_live, mixed_short, mixed_long, mixed_bare;
    bool same_frozen = false, same_live = false;
    double enc_ms[2] = {}, enc_live_ms[2] = {};
    uint64_t on_cards = 0, on_cards_lent = 0, on_cards_after = 0;

    // ---- Pass 1: 1-GPU baseline (frozen tier) ----
    std::printf("=== mistral5_tp2_parity: Pass 1 (1-GPU reference) ===\n");
    {
        bm::Started st;
        bm::Result r = adapter->start(make_req(model_path, profile_path, false, 4, true, tier_vram), st);
        if (!r.ok()) {
            std::printf("1-GPU start failed: %s\n", r.message.c_str());
            return 1;
        }
        n_vocab = st.model->desc().n_vocab;
        bm::ModelSession& sess = *st.sessions.front();
        if (!run_fixture_plain(sess, n_vocab, "one", one_tok, 1, false, ref_one) ||
            !run_fixture_plain(sess, n_vocab, "conv", conv_ids, n_gen_short, false, ref_res[0]) ||
            !run_fixture_plain(sess, n_vocab, "struct", struct_ids, n_gen_short, false, ref_res[1]) ||
            !run_fixture_plain(sess, n_vocab, "prose", prose_ids, n_gen_short, false, ref_res[2]) ||
            !run_fixture_plain(sess, n_vocab, "pp16384", pp16k, n_gen_pp, false, ref_res[3])) {
            return 1;
        }
    }

    // ---- Pass 2: tensor mode, frozen tier (deterministic parity + spec4 vs plain identity) ----
    std::printf("=== mistral5_tp2_parity: Pass 2 (tensor mode, frozen-tier parity) ===\n");
    {
        bm::Started st;
        bm::Result r = adapter->start(make_req(model_path, profile_path, true, 4, true, tier_vram, vision), st);
        if (!r.ok()) {
            std::printf("tensor frozen start failed: %s\n", r.message.c_str());
            return 1;
        }
        bm::ModelSession& sess = *st.sessions.front();
        if (!run_fixture_plain(sess, n_vocab, "one", one_tok, 1, false, tp_one) ||
            !run_fixture_plain(sess, n_vocab, "conv", conv_ids, n_gen_short, true, tp_frozen[0]) ||
            !run_fixture_spec(sess, "conv", conv_ids, n_gen_short, 4, spec_conv) ||
            !run_fixture_plain(sess, n_vocab, "struct", struct_ids, n_gen_short, true, tp_frozen[1]) ||
            !run_fixture_spec(sess, "struct", struct_ids, n_gen_short, 4, spec_struct) ||
            !run_fixture_spec32(sess, n_vocab, "struct", struct_ids, tp_frozen[1].tokens, spec32_full, spec32_part) ||
            !run_fixture_plain(sess, n_vocab, "prose", prose_ids, n_gen_short, true, tp_frozen[2]) ||
            !run_fixture_spec(sess, "prose", prose_ids, n_gen_short, 4, spec_prose) ||
            !run_fixture_plain(sess, n_vocab, "pp16384", pp16k, n_gen_pp, true, tp_frozen[3])) {
            return 1;
        }
        const auto& m = static_cast<const m5::Mistral5Model&>(*st.model);
        if (vision && (!run_fixture_rows(sess, m, "conv", conv_ids, 0, rows_short) ||
                       !run_fixture_rows(sess, m, "pp16384", pp16k, 0, rows_long) || !check_encode(sess, same_frozen, enc_ms)))
            return 1;
        if (vision && (!run_fixture_rows(sess, m, "split pp16384", pp16k, 20, split_frozen, true) ||
                       !run_fixture_rows(sess, m, "split pp16384", pp16k, 20, rows_split)))
            return 1;
        // pictures that start and end inside a window and inside a card's own rows, one across both cards' rows, one at
        // the read's end; `bare` leaves the pictures' rows out, so it must answer differently
        const int nc = (int) conv_ids.size() - 1, np = (int) pp16k.size() - 1;
        if (vision && (!run_fixture_mixed(sess, m, "conv", conv_ids, {{3, nc / 2}, {nc / 2 + 5, nc - 2}}, mixed_short) ||
                       !run_fixture_mixed(sess, m, "pp16384", pp16k, {{37, 1101}, {1102, 3000}, {7001, 9300}, {np - 700, np}}, mixed_long)))
            return 1;
        if (vision) {
            std::vector<int32_t> blank = pp16k;
            std::fill(blank.begin() + (np - 700), blank.begin() + np, m.geo().img_token);
            if (!run_fixture_plain(sess, n_vocab, "bare", blank, 1, false, mixed_bare)) return 1;
        }
    }

    // ---- Pass 3: tensor mode, live dynamic promotion (64K context) ----
    std::printf("=== mistral5_tp2_parity: Pass 3 (tensor mode, live dynamic promotion) ===\n");
    const auto live_requests = [&](bm::ModelSession& sess, std::vector<FixtureResult>& out, std::vector<int32_t>& spec,
                                   std::vector<float>& spec_logits1) {
        return run_fixture_plain(sess, n_vocab, "live:conv", conv_ids, n_gen_short, true, out[0]) &&
               run_fixture_spec(sess, "live:conv", conv_ids, n_gen_short, 4, spec, &spec_logits1, n_vocab) &&
               run_fixture_plain(sess, n_vocab, "live:struct", struct_ids, n_gen_short, true, out[1]) &&
               run_fixture_plain(sess, n_vocab, "live:prose", prose_ids, n_gen_short, true, out[2]) &&
               run_fixture_plain(sess, n_vocab, "live:pp16384", pp16k, n_gen_pp, true, out[3]);
    };
    {
        bm::Started st;
        bm::Result r = adapter->start(make_req(model_path, profile_path, true, 4, false, -1, vision), st);
        if (!r.ok()) {
            std::printf("tensor live start failed: %s\n", r.message.c_str());
            return 1;
        }
        bm::ModelSession& sess = *st.sessions.front();
        if (!live_requests(sess, tp_live, live_spec_conv, live_spec_logits1)) return 1;
        if (vision) {   // full cards: the pictures' room is lent, stays out through the text before them, and comes back
            const auto& m = static_cast<const m5::Mistral5Model&>(*st.model);
            on_cards = m.tp_experts()->gpu_bytes(-1);
            if (!check_encode(sess, same_live, enc_live_ms)) return 1;
            on_cards_lent = m.tp_experts()->gpu_bytes(-1);
            if (!run_fixture_rows(sess, m, "live:pp16384", pp16k, 20, rows_live)) return 1;
            on_cards_after = m.tp_experts()->gpu_bytes(-1);
        }
    }
    if (vision) {
        bm::Started st;
        bm::Result r = adapter->start(make_req(model_path, profile_path, true, 4, false, -1, vision), st);
        if (!r.ok()) {
            std::printf("tensor live start failed: %s\n", r.message.c_str());
            return 1;
        }
        bm::ModelSession& sess = *st.sessions.front();
        std::vector<FixtureResult> again(4);
        std::vector<int32_t> spec;
        std::vector<float> spec_logits1;
        if (!live_requests(sess, again, spec, spec_logits1) ||
            !run_fixture_rows(sess, static_cast<const m5::Mistral5Model&>(*st.model), "live:pp16384", pp16k, 20, split_live, true))
            return 1;
    }

    bool all_ok = true;
    {
        const ParityStats s = compare_fixture(ref_one, tp_one);
        // Exact arithmetic check: require top-1 match unless the reference top-2 sit within the allowed logit budget
        // (0.25) and tensor mode picks the reference runner-up.
        const bool top1_ok = s.top1_match == 1 || (s.r_margin <= 0.25 && s.g_top1 == s.r_top2);
        const bool pass = s.nan_count == 0 && s.cosine >= 0.9999 && s.max_abs <= 0.25 && s.kl_div <= 0.01 && top1_ok;
        std::printf("  %-14s: cosine=%.7f kl=%.5f max_abs=%.5f top1=%d (ref %d/%d +%.4f, tp %d/%d +%.4f) greedy=%d/%d -> %s\n",
                    "one-token", s.cosine, s.kl_div, s.max_abs, s.top1_match,
                    s.r_top1, s.r_top2, s.r_margin, s.g_top1, s.g_top2, s.g_margin,
                    s.tok_matches, s.tok_total, pass ? "PASS" : "FAIL");
        if (!pass) all_ok = false;
    }

    // Across multi-token 512-expert top-10 prompts, K-split / fused-AR 1-ULP rounding can occasionally flip a boundary
    // router slot and perturb low-probability negative logits without affecting the output distribution. Gate
    // distribution parity directly (KL(softmax_ref || softmax_tp), top-8 overlap, margin-aware top-1) alongside full
    // logit sanity bounds; exact arithmetic parity is gated on one-token and spec4/s32 vs plain.
    const char* names[4] = {"conv", "struct", "prose", "pp16384"};
    for (int i = 0; i < 4; ++i) {
        const ParityStats s = compare_fixture(ref_res[(size_t) i], tp_frozen[(size_t) i]);
        const bool is_pp = (i == 3);
        const bool top1_ok = is_pp ? (s.top1_match == 1 || (s.r_margin <= 0.50 && s.g_top1_in_ref_top4))
                                   : (s.top1_match == 1 || (s.r_margin <= 0.50 && s.g_top1 == s.r_top2));
        const bool pass = is_pp
                              ? (s.nan_count == 0 && s.kl_div <= 0.20 && s.top8_overlap >= 6 && top1_ok &&
                                 s.cosine >= 0.97 && s.max_abs <= 4.0)
                              : (s.nan_count == 0 && s.kl_div <= 0.05 && s.top8_overlap >= 6 && top1_ok &&
                                 s.cosine >= 0.95 && s.max_abs <= 6.0);
        std::printf("  frozen %-7s: cosine=%.7f kl=%.5f top8=%d/8 max_abs=%.5f top1=%d (ref %d/%d +%.4f, tp %d/%d +%.4f) greedy=%d/%d -> %s\n",
                    names[i], s.cosine, s.kl_div, s.top8_overlap, s.max_abs, s.top1_match,
                    s.r_top1, s.r_top2, s.r_margin, s.g_top1, s.g_top2, s.g_margin,
                    s.tok_matches, s.tok_total, pass ? "PASS" : "FAIL");
        if (!pass) {
            for (size_t t = 0; t < ref_res[(size_t) i].tokens.size(); ++t) {
                if (ref_res[(size_t) i].tokens[t] != tp_frozen[(size_t) i].tokens[t]) {
                    std::printf("    first token diff at step %zu: ref=%d tp2=%d\n",
                                t, ref_res[(size_t) i].tokens[t], tp_frozen[(size_t) i].tokens[t]);
                    break;
                }
            }
            all_ok = false;
        }
    }

    auto check_spec = [&](const char* nm, const std::vector<int32_t>& plain, const std::vector<int32_t>& spec) {
        int m = 0;
        for (size_t i = 0; i < plain.size(); ++i)
            if (plain[i] == spec[i]) ++m;
        const bool pass = (m == (int) plain.size());
        std::printf("  spec4  %-7s: %d/%zu -> %s\n", nm, m, plain.size(), pass ? "PASS" : "FAIL");
        if (!pass) {
            for (size_t i = 0; i < plain.size(); ++i)
                if (plain[i] != spec[i]) {
                    std::printf("    first spec diff at %zu: plain=%d spec=%d\n", i, plain[i], spec[i]);
                    break;
                }
            all_ok = false;
        }
    };
    check_spec("conv", tp_frozen[0].tokens, spec_conv);
    check_spec("struct", tp_frozen[1].tokens, spec_struct);
    check_spec("prose", tp_frozen[2].tokens, spec_prose);
    check_spec("s32:ful", tp_frozen[1].tokens, spec32_full);
    check_spec("s32:prt", tp_frozen[1].tokens, spec32_part);
    // On a live promoting tier, dynamic CPU (q8_0) -> GPU (q8_1) promotions between runs can shift logits by ~0.02 and
    // flip a near-tied greedy step; verify the live spec4 verify-window logits directly against live plain step 1.
    {
        FixtureResult a{"live_plain1", tp_live[0].logits1, {}, {tp_live[0].tokens[1]}};
        FixtureResult b{"live_spec1", live_spec_logits1, {}, {live_spec_conv[1]}};
        const ParityStats s = compare_fixture(a, b);
        const bool pass = s.nan_count == 0 && s.cosine >= 0.995 && s.max_abs <= 1.0 && s.top1_match == 1 &&
                          (int) live_spec_conv.size() == n_gen_short;
        std::printf("  spec4  live:cv: cosine=%.7f max_abs=%.5f top1=%d len=%zu/%d -> %s\n",
                    s.cosine, s.max_abs, s.top1_match, live_spec_conv.size(), n_gen_short, pass ? "PASS" : "FAIL");
        if (!pass) all_ok = false;
    }

    for (int i = 0; i < 4; ++i) {
        const ParityStats s = compare_fixture(ref_res[(size_t) i], tp_live[(size_t) i]);
        const bool is_pp = (i == 3);
        // Live pass runs full auto-sized VRAM with dynamic promotion; gate distribution parity against the 1-GPU
        // reference alongside full-vector sanity bounds.
        const bool top1_ok = is_pp ? (s.top1_match == 1 || (s.r_margin <= 0.50 && s.g_top1_in_ref_top4))
                                   : (s.top1_match == 1 || (s.r_margin <= 0.50 && s.g_top1 == s.r_top2));
        const bool pass = is_pp
                              ? (s.nan_count == 0 && s.kl_div <= 0.20 && s.top8_overlap >= 6 && top1_ok &&
                                 s.cosine >= 0.96 && s.max_abs <= 4.5)
                              : (s.nan_count == 0 && s.kl_div <= 0.08 && s.top8_overlap >= 6 && top1_ok &&
                                 s.cosine >= 0.95 && s.max_abs <= 6.0);
        std::printf("  live   %-7s: cosine=%.7f kl=%.5f top8=%d/8 max_abs=%.5f top1=%d (ref %d/%d +%.4f, tp %d/%d +%.4f) greedy=%d/%d -> %s\n",
                    names[i], s.cosine, s.kl_div, s.top8_overlap, s.max_abs, s.top1_match,
                    s.r_top1, s.r_top2, s.r_margin, s.g_top1, s.g_top2, s.g_margin,
                    s.tok_matches, s.tok_total, pass ? "PASS" : "FAIL");
        if (!pass) all_ok = false;
    }

    if (vision) {
        // The prompt path adds the experts' rows with FP32 atomics, so two reads of the same tokens can differ too.
        const auto close = [](const ParityStats& s) {
            const bool top1_ok = s.top1_match == 1 || (s.r_margin <= 0.50 && s.g_top1_in_ref_top4);
            return s.nan_count == 0 && s.kl_div <= 0.20 && s.top8_overlap >= 6 && top1_ok && s.cosine >= 0.97 && s.max_abs <= 4.0;
        };
        const auto check_rows = [&](const char* nm, const FixtureResult& ref, const FixtureResult& got, bool exact) {
            const ParityStats s = compare_fixture(ref, got);
            const bool pass = exact ? s.nan_count == 0 && ref.logits0 == got.logits0 : close(s);
            std::printf("  rows   %-7s: cosine=%.7f kl=%.5f top8=%d/8 max_abs=%.5f top1=%d%s -> %s\n", nm, s.cosine, s.kl_div,
                        s.top8_overlap, s.max_abs, s.top1_match, exact ? " (exact)" : "", pass ? "PASS" : "FAIL");
            if (!pass) all_ok = false;
        };
        check_rows("conv", tp_frozen[0], rows_short, true);
        check_rows("pp16384", tp_frozen[3], rows_long, false);
        check_rows("spl:pp", split_frozen, rows_split, false);
        check_rows("live:pp", split_live, rows_live, false);
        check_rows("mix:cnv", tp_frozen[0], mixed_short, true);
        check_rows("mix:pp", tp_frozen[3], mixed_long, false);
        if (close(compare_fixture(tp_frozen[3], mixed_bare))) {   // or the bounds could not tell a picture left out
            std::printf("  rows   bare   : a prompt without its last picture is within the bounds -> FAIL\n");
            all_ok = false;
        }
        const bool back = on_cards_after >= on_cards;
        std::printf("  encode frozen : cards agree=%d, two pictures %.0f ms one after the other, %.0f ms side by side -> %s\n",
                    (int) same_frozen, enc_ms[0], enc_ms[1], same_frozen ? "PASS" : "FAIL");
        std::printf("  encode live   : cards agree=%d, %.0f ms, %.0f ms; experts on the cards %.2f GiB, %.2f lent out to, %.2f after -> %s\n",
                    (int) same_live, enc_live_ms[0], enc_live_ms[1], (double) on_cards / (1 << 30),
                    (double) on_cards_lent / (1 << 30), (double) on_cards_after / (1 << 30), same_live && back ? "PASS" : "FAIL");
        if (!same_frozen || !same_live || !back) all_ok = false;
    }

    std::printf("mistral5_tp2_parity: %s\n", all_ok ? "ALL PASSED" : "FAILED");
    return all_ok ? 0 : 1;
}
