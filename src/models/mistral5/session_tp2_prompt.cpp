// src/models/mistral5/session_tp2_prompt.cpp - a --gpu-mode tensor session's prompt read (its text and pictures together,
// in the prompt path or decode windows), its pictures' encode on one card or both, and the room the experts lend for it.
#include "models/mistral5/session_internal.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>

namespace basalt::models::mistral5 {

bool TpPromptPath::borrow(uint64_t room0, uint64_t room1, std::string& err) {
    if (began_ && !end(err)) return false;
    TpExpertStore* ex = m_.tp_experts();
    TpWorker& worker = m_.tp_worker();
    const uint64_t room[2] = {room0, room1};
    size_t fr[2] = {}, tot[2] = {};
    bool asked = false;
    const auto fits = [&] {
        bool q0 = false, q1 = false;
        worker.run_pair([&] { q0 = cudaMemGetInfo(&fr[0], &tot[0]) == cudaSuccess; },
                        [&] { q1 = cudaMemGetInfo(&fr[1], &tot[1]) == cudaSuccess; });
        asked = q0 && q1;
        for (int r = 0; r < 2; ++r)
            if (room[r] > 0 && fr[r] < ex->free_floor() + room[r]) return false;
        return asked;
    };
    // the windows in hand done and the experts' tables written, before copies move and after
    const auto tables = [&] {
        bool s0 = false, s1 = false;
        const auto sync = [&] {
            worker.run_pair([&] { s0 = cudaStreamSynchronize(m_.stream(0)) == cudaSuccess; },
                            [&] { s1 = cudaStreamSynchronize(m_.stream(1)) == cudaSuccess; });
            return s0 && s1;
        };
        if (sync() && ex->prompt_begin(m_.stream(0), m_.stream(1), worker, err) && sync()) return true;
        if (err.empty()) err = "tensor-mode session stream failed";
        return false;
    };
    if (fits()) return true;
    if (asked) {
        if (!tables()) return false;
        lent_ = true;
        const bool lent = ex->lend(room0, room1, worker, /*allow_mtp=*/true);
        if (!tables()) return false;
        if (lent && fits()) return true;
    }
    const int r = room[0] > 0 && fr[0] < ex->free_floor() + room[0] ? 0 : 1;
    const std::string why = !asked ? "cannot query free memory for the image encoder"
                                   : "no room on GPU " + std::to_string(m_.device(r)) + " for the image encoder (" +
                                         std::to_string(room[r] >> 20) + " MiB, " + std::to_string(fr[r] >> 20) + " MiB free)";
    if (end(err)) err = why;
    return false;
}

// Tensor mode: one picture on the main card, two on a card each. The encoder's buffers stay open for all the request's
// pictures (images_done closes them), and the room the experts lent for them stays out for the prompt that follows.
model::Result Session::encode_images_tp2(ImageRead* reads, int n) {
    ImageEncoder& enc = m_.encoder();
    if (!enc.staged()) return {model::Status::NotImplemented, "mistral5: started without --vision"};
    if (n < 1 || n > ImageEncoder::kLanes) return {model::Status::Error, "mistral5: " + std::to_string(n) + " pictures at once"};
    std::vector<float> brk, end;
    if (!image_tokens(brk, end)) return {model::Status::Error, "mistral5: reading the image tokens' embeddings failed"};
    const uint64_t room = enc.region_bytes();
    std::string err;
    if (!tp_prompt_->borrow(enc.held(0) ? 0 : room, n < 2 || enc.held(1) ? 0 : room, err))
        return {model::Status::Error, "mistral5: " + err};
    bool ok[2] = {true, true};
    std::string e[2];
    const auto read = [&](int r) {
        if (r >= n) return;
        reads[r].grid = {};
        ok[r] = enc.hold(r, e[r]) && enc.encode(reads[r].data, reads[r].bytes, brk.data(), end.data(), reads[r].rows,
                                                reads[r].n_rows, reads[r].grid.w, reads[r].grid.h, e[r], r);
    };
    m_.tp_worker().run_pair([&] { read(0); }, [&] { read(1); });
    for (int r = 0; r < 2; ++r)
        if (!ok[r]) return {model::Status::Error, "mistral5: " + e[r]};
    return {};
}

void PictureRows::to_streams(int64_t pos, int rows, int width, float* scratch, float* streams, cudaStream_t st) const {
    in(pos, rows, width, [&](int at, const float* x, int count) {
        float* dev = scratch + (size_t) at * width;
        if (cudaMemcpyAsync(dev, x, (size_t) count * width * 4, cudaMemcpyHostToDevice, st) != cudaSuccess)
            throw std::runtime_error("cannot copy the picture's rows");
        replicate_streams(dev, count, width, streams + (size_t) at * kStreams * width, st);
    });
}

// A window with pictures among its rows to a card's streams.
void Session::picture_window_tp2(int rank, const PictureRows& pics, int64_t pos0, int rows) {
    const cudaStream_t st = rank == 0 ? stream_ : r1_.stream;
    Work& w = rank == 0 ? w_ : r1_.w;
    embed_streams(m_.embedding(), w.io, rows, g_.n_embd, w.streams, st);
    pics.to_streams(pos0, rows, g_.n_embd, w.hn, w.streams, st);
}

bool Session::prefill_tp2(const model::PrefillRequest& r, std::string& err) {
    const PictureRows pics{r.images, r.n_images};
    if (!settle(r.pos, err)) return false;
    hist_.resize((size_t) std::min<int64_t>(r.pos, (int64_t) hist_.size()));
    m_.draft_ctx(r.tokens, r.n_tokens, -1, stream_);
    int done = 0;
    bool windows = false;
    for (int t0 = 0; t0 < r.n_tokens;) {
        if (r.stop && r.stop()) break;
        const int64_t at = r.pos + t0;
        const int32_t* tk = r.tokens + t0;
        int n = r.n_tokens - t0;
        if (t0 > 0 && !settle(at, err)) return false;
        const bool tail = n <= chunk_from();
        if (windows || tail) {
            // End the prompt path (reclaiming VRAM slots) before decode tail windows run promotions. The image encoder's
            // loan stays out over a short read: the conversation's first decode window gives it back.
            if (tp_prompt_->began() && !prompt_end(err)) return false;
            n = std::min(w_.R, n);
            if (!forward_tp2(tk, n, at, 0, 0, err, false, false, pics.any(at, n) ? &pics : nullptr)) return false;
        } else {
            if (!tp_prompt_->run_pass(*this, tk, pics, n, at, r.stop, windows, err)) {
                if (err == "cancelled") {
                    err.clear();
                    break;
                }
                return false;
            }
            if (windows) continue;   // retry this slice in decode windows
        }
        hist_.insert(hist_.end(), tk, tk + n);
        t0 += n;
        done = t0;
        if (r.progress && (n > w_.R || t0 % (64 * w_.R) == 0 || t0 == r.n_tokens)) {
            m_.tp_worker().run_pair([&] { cudaStreamSynchronize(stream_); }, [&] { cudaStreamSynchronize(r1_.stream); });
            r.progress(t0);
        }
    }
    head_rows_ = 0;
    head_full_ = true;
    bool s0 = false, s1 = false;
    m_.tp_worker().run_pair([&] { s0 = cudaStreamSynchronize(stream_) == cudaSuccess; },
                            [&] { s1 = cudaStreamSynchronize(r1_.stream) == cudaSuccess; });
    if (!s0 || !s1 || m_.tp_timed_out_any()) {
        m_.tp_recover_or_exit(2000);
        err = "tensor-mode prompt sync failed";
        return false;
    }
    if (done == r.n_tokens) stale_ = false;
    return true;
}

}  // namespace basalt::models::mistral5
