#include "models.h"

#include "llama-impl.h"
#include "llama-kv-cache.h"

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

// [Hazkey Community Patch]
// zenz-v3.5 (HC4 + GQA + Top-1 MoE + Engram)
// azooKey/llama.cppのPR #1 (1d50055985) とモデルの参照実装 (Miwa-Keita/zenz-v3.5-xsmallのmodeling_zenz_hc.py) を基に、標準のggml演算で書き直したもの
// 対応するのは、公式のGGUFの形のみとする (QKVとgate/upは、まとめたテンソルを使用する)

static constexpr int64_t ZENZ_HC = 4; // 残差の本数

// Engram: 直前のトークン列のハッシュで引く表 (2-gram、3-gram、4-gram)
static constexpr int      ZENZ_ENGRAM_TABLES            = 3;
static constexpr int      ZENZ_ENGRAM_HISTORY           = 6;  // 参照する直前のトークン数 (3-gramの範囲 + マーカーの長さ)
static constexpr int64_t  ZENZ_ENGRAM_DIM               = 32; // queryとkeyの幅
static constexpr int64_t  ZENZ_ENGRAM_WIDTHS[]          = { 32, 16, 16 };
static constexpr int64_t  ZENZ_ENGRAM_WIDTH             = 64; // 表3枚の幅の合計
static constexpr uint32_t ZENZ_ENGRAM_SALTS[]           = { 0x85ebca77u, 0xc2b2ae3du, 0x27d4eb2fu };
// 読みと出力の境のマーカー (3バイトのトークン列を新しい順に並べたもの)
static constexpr uint32_t ZENZ_ENGRAM_MARKER[]          = { 203, 120, 172 };
static constexpr int      ZENZ_ENGRAM_MARKER_LEN        = 3;

void llama_model_zenz_hc4::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);

    // ヘッドとRoPEの構成が合わないと、推論中のGGML_ASSERTで変換サーバごと停止する
    const uint32_t n_head    = hparams.n_head();
    const uint32_t n_head_kv = hparams.n_head_kv();
    const uint32_t n_rot     = hparams.n_rot();
    bool valid = n_head > 0 && n_head_kv > 0 && n_head % n_head_kv == 0 &&
        n_rot > 0 && n_rot % 2 == 0 && n_rot == hparams.n_embd_head_k() && n_rot == hparams.n_embd_head_v();
    for (uint32_t il = 1; il < hparams.n_layer_all; ++il) {
        valid = valid && hparams.n_head(il) == n_head && hparams.n_head_kv(il) == n_head_kv;
    }
    if (!valid) {
        throw std::runtime_error(format("zenz-hc4: unsupported attention configuration (head = %u, head_kv = %u, key = %u, value = %u, rot = %u)",
                    n_head, n_head_kv, hparams.n_embd_head_k(), hparams.n_embd_head_v(), n_rot));
    }

    type = LLM_TYPE_UNKNOWN;
}

void llama_model_zenz_hc4::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;

    // 分けた形のテンソルは使用しないため読み飛ばす
    const int skip = TENSOR_NOT_REQUIRED | TENSOR_SKIP;

    tok_embd    = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD,  "weight"), {n_embd, n_vocab}, 0);
    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), {n_embd}, 0);
    output      = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD,  "weight"), {n_embd, n_vocab}, TENSOR_DUPLICATED);

    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];

        const auto has_tensor = [&](llm_tensor t) {
            return ml.get_tensor_meta(tn(t, "weight", i).str().c_str()) != nullptr;
        };

        // attention
        // create_tensor_qkvはattn_qkvが無いと分けた形へ切り替わり、下の読み飛ばしと2重になるため先に確認する
        if (!has_tensor(LLM_TENSOR_ATTN_QKV)) {
            throw std::runtime_error(format("zenz-hc4: blk.%d.attn_qkv.weight is missing", i));
        }
        layer.attn_norm = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", i), {n_embd}, 0);
        create_tensor_qkv(layer, i, n_embd, n_embd_head_k * n_head, n_embd_k_gqa, n_embd_v_gqa, 0);
        create_tensor(tn(LLM_TENSOR_ATTN_Q, "weight", i), {n_embd, n_embd_head_k * n_head}, skip);
        create_tensor(tn(LLM_TENSOR_ATTN_K, "weight", i), {n_embd, n_embd_k_gqa}, skip);
        create_tensor(tn(LLM_TENSOR_ATTN_V, "weight", i), {n_embd, n_embd_v_gqa}, skip);
        layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), {n_embd_head_k * n_head, n_embd}, 0);

        // 残差の読み書きの重み (前半4つ = 読み、後半4つ = 書き)
        layer.hc_attn_router   = create_tensor(tn(LLM_TENSOR_HC_ATTN_ROUTER, "weight", i), {ZENZ_HC * n_embd, 2 * ZENZ_HC}, 0);
        layer.hc_attn_router_b = create_tensor(tn(LLM_TENSOR_HC_ATTN_ROUTER, "bias",   i), {2 * ZENZ_HC}, 0);
        layer.hc_ffn_router    = create_tensor(tn(LLM_TENSOR_HC_FFN_ROUTER,  "weight", i), {ZENZ_HC * n_embd, 2 * ZENZ_HC}, 0);
        layer.hc_ffn_router_b  = create_tensor(tn(LLM_TENSOR_HC_FFN_ROUTER,  "bias",   i), {2 * ZENZ_HC}, 0);

        // Engram (3枚とも揃っているか、1枚も無い)
        const llm_tensor tables[ZENZ_ENGRAM_TABLES] = { LLM_TENSOR_ENGRAM_TABLE2, LLM_TENSOR_ENGRAM_TABLE3, LLM_TENSOR_ENGRAM_TABLE4 };
        int n_tables = 0;
        for (const auto table : tables) {
            n_tables += has_tensor(table);
        }
        if (n_tables != 0) {
            if (n_tables != ZENZ_ENGRAM_TABLES) {
                throw std::runtime_error(format("zenz-hc4: layer %d has %d of %d engram tables", i, n_tables, ZENZ_ENGRAM_TABLES));
            }
            for (int k = 0; k < ZENZ_ENGRAM_TABLES; ++k) {
                const auto table = tn(tables[k], "weight", i);
                const ggml_tensor * meta = ml.get_tensor_meta(table.str().c_str());
                const int64_t n_rows = meta->ne[1];
                // 行番号は「行数 - 1」のマスクで求め、int32で渡す
                if (n_rows < 1 || n_rows > INT32_MAX || (n_rows & (n_rows - 1)) != 0) {
                    throw std::runtime_error(format("zenz-hc4: %s must have a power-of-two row count, got %lld",
                                table.str().c_str(), (long long) n_rows));
                }
                // ggml_get_rowsが対応しない型は推論中に停止する
                if (meta->type != GGML_TYPE_F16) {
                    throw std::runtime_error(format("zenz-hc4: %s must be F16, got %s",
                                table.str().c_str(), ggml_type_name(meta->type)));
                }
                layer.zenz_engram_tables[k] = create_tensor(table, {ZENZ_ENGRAM_WIDTHS[k], n_rows}, 0);
            }
            layer.zenz_engram_query = create_tensor(tn(LLM_TENSOR_ENGRAM_QUERY, "weight", i), {n_embd, ZENZ_ENGRAM_DIM}, 0);
            layer.zenz_engram_key   = create_tensor(tn(LLM_TENSOR_ENGRAM_KEY,   "weight", i), {ZENZ_ENGRAM_WIDTH, ZENZ_ENGRAM_DIM}, 0);
            layer.zenz_engram_value = create_tensor(tn(LLM_TENSOR_ENGRAM_VALUE, "weight", i), {ZENZ_ENGRAM_WIDTH, n_embd}, 0);
        }

        // feed-forward (一部の層のみTop-1 MoE)
        layer.ffn_norm = create_tensor(tn(LLM_TENSOR_FFN_NORM, "weight", i), {n_embd}, 0);
        if (has_tensor(LLM_TENSOR_FFN_GATE_INP)) {
            layer.ffn_gate_inp     = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,     "weight", i), {n_embd, n_expert}, 0);
            layer.ffn_gate_up_exps = create_tensor(tn(LLM_TENSOR_FFN_GATE_UP_EXPS, "weight", i), {n_embd, 2 * n_ff, n_expert}, 0);
            layer.ffn_down_exps    = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS,    "weight", i), {n_ff, n_embd, n_expert}, 0);
            create_tensor(tn(LLM_TENSOR_FFN_GATE_EXPS, "weight", i), {n_embd, n_ff, n_expert}, skip);
            create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,   "weight", i), {n_embd, n_ff, n_expert}, skip);
        } else {
            layer.ffn_gate_up = create_tensor(tn(LLM_TENSOR_FFN_GATE_UP, "weight", i), {n_embd, 2 * n_ff}, 0);
            layer.ffn_down    = create_tensor(tn(LLM_TENSOR_FFN_DOWN,    "weight", i), {n_ff, n_embd}, 0);
            create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", i), {n_embd, n_ff}, skip);
            create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), {n_embd, n_ff}, skip);
        }
    }
}

namespace {

// Engramの表の行番号
class llm_graph_input_zenz_engram : public llm_graph_input_i {
public:
    llm_graph_input_zenz_engram(const llama_kv_cache_context * mctx, uint32_t n_vocab) : mctx(mctx), n_vocab(n_vocab) {}

    void set_input(const llama_ubatch * ubatch) override {
        // 位置に穴があるとget_prev_tokensは手前のセルで代用する (PR #1は語彙数で埋める)
        // Hazkey Communityは1シーケンスの連続した位置のみを使用するため、差は出ない
        std::vector<llama_token> prev;
        mctx->get_prev_tokens(*ubatch, ZENZ_ENGRAM_HISTORY, prev);

        std::vector<int32_t> ids[ZENZ_ENGRAM_TABLES];
        for (auto & v : ids) {
            v.resize(ubatch->n_tokens);
        }

        for (uint32_t i = 0; i < ubatch->n_tokens; ++i) {
            // hist[k] = k個前のトークン (足りない分は語彙数で埋める)
            uint32_t hist[ZENZ_ENGRAM_HISTORY + 1];
            hist[0] = (uint32_t) ubatch->token[i];
            for (int lag = 1; lag <= ZENZ_ENGRAM_HISTORY; ++lag) {
                const llama_token t = prev[i * ZENZ_ENGRAM_HISTORY + (ZENZ_ENGRAM_HISTORY - lag)];
                hist[lag] = t == LLAMA_TOKEN_NULL ? n_vocab : (uint32_t) t;
            }

            const auto is_marker = [&](int k) {
                return hist[k] == ZENZ_ENGRAM_MARKER[0] && hist[k + 1] == ZENZ_ENGRAM_MARKER[1] && hist[k + 2] == ZENZ_ENGRAM_MARKER[2];
            };

            // マーカーを見つけたら、それより前はマーカーを飛ばしたトークンを使用する
            bool skip_marker = is_marker(0);
            uint32_t hash = (hist[skip_marker ? ZENZ_ENGRAM_MARKER_LEN : 0] + 1) * 0x9e3779b1u;
            for (int lag = 1; lag <= ZENZ_ENGRAM_TABLES; ++lag) {
                skip_marker = skip_marker || is_marker(lag);
                hash ^= (hist[lag + (skip_marker ? ZENZ_ENGRAM_MARKER_LEN : 0)] + 1) * ZENZ_ENGRAM_SALTS[lag - 1];
                const uint32_t mixed = (hash ^ (hash >> 16)) * 0x7feb352du;
                ids[lag - 1][i] = (int32_t) ((mixed ^ (mixed >> 15)) & mask[lag - 1]);
            }
        }

        for (int k = 0; k < ZENZ_ENGRAM_TABLES; ++k) {
            if (rows[k]->buffer) {
                ggml_backend_tensor_set(rows[k], ids[k].data(), 0, ids[k].size() * sizeof(int32_t));
            }
        }
    }

    bool can_reuse(const llm_graph_params & params) override {
        mctx = static_cast<const llama_kv_cache_context *>(params.mctx);
        return params.ubatch.token && rows[0]->ne[0] == (int64_t) params.ubatch.n_tokens;
    }

    ggml_tensor * rows[ZENZ_ENGRAM_TABLES] = {}; // I32 [n_tokens]
    uint32_t      mask[ZENZ_ENGRAM_TABLES] = {};

private:
    const llama_kv_cache_context * mctx;
    const uint32_t n_vocab;
};

} // namespace

std::unique_ptr<llm_graph_context> llama_model_zenz_hc4::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(*this, params);
}

// 残差4本を重み付きで混ぜて1本にする (writeには書き込みの重みを返す)
ggml_tensor * llama_model_zenz_hc4::graph::build_hc_read(
        ggml_tensor * streams, ggml_tensor * router, ggml_tensor * router_b, ggml_tensor ** write) const {
    const int64_t n = streams->ne[2];

    // [4*n_embd, 1, n] にするのは、9トークン以上で行列積の経路へ入りGPUが急に遅くなるのを避けるため
    ggml_tensor * x = ggml_rms_norm(ctx0, ggml_reshape_2d(ctx0, streams, ZENZ_HC * n_embd, n), hparams.f_norm_rms_eps);
    x = ggml_reshape_3d(ctx0, x, ZENZ_HC * n_embd, 1, n);

    ggml_tensor * gates = ggml_add(ctx0, ggml_mul_mat(ctx0, router, x), router_b);
    gates = ggml_reshape_2d(ctx0, gates, 2 * ZENZ_HC, n);

    ggml_tensor * read = ggml_view_2d(ctx0, gates, ZENZ_HC, n, gates->nb[1], 0);
    // softmaxは連続したテンソルが必要 (1トークンの場合はviewのまま連続になる)
    // グラフの予約ではn = 0になるため、n > 1では判定しない
    if (n != 1) {
        read = ggml_cont(ctx0, read);
    }

    *write = ggml_view_2d(ctx0, gates, ZENZ_HC, n, gates->nb[1], ZENZ_HC * gates->nb[0]);
    *write = ggml_scale(ctx0, ggml_sigmoid(ctx0, *write), 2.0f);

    return ggml_dsv4_hc_pre(ctx0, streams, ggml_soft_max(ctx0, read));
}

// 直前のトークン列で引いた表の値を加える
ggml_tensor * llama_model_zenz_hc4::graph::build_engram(
        const llama_model & model, const llama_layer & layer, ggml_tensor * cur) {
    GGML_ASSERT(ubatch.token);

    auto inp = std::make_unique<llm_graph_input_zenz_engram>(
            static_cast<const llama_kv_cache_context *>(mctx), (uint32_t) model.vocab.n_tokens());

    ggml_tensor * memory = nullptr;
    for (int k = 0; k < ZENZ_ENGRAM_TABLES; ++k) {
        ggml_tensor * table = layer.zenz_engram_tables[k];

        inp->mask[k] = (uint32_t) table->ne[1] - 1;
        inp->rows[k] = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
        ggml_set_input(inp->rows[k]);

        ggml_tensor * rows = ggml_get_rows(ctx0, table, inp->rows[k]);
        memory = memory ? ggml_concat(ctx0, memory, rows, 0) : rows;
    }
    res->add_input(std::move(inp));

    ggml_tensor * query = ggml_rms_norm(ctx0, ggml_mul_mat(ctx0, layer.zenz_engram_query, cur),    1e-6f);
    ggml_tensor * key   = ggml_rms_norm(ctx0, ggml_mul_mat(ctx0, layer.zenz_engram_key,   memory), 1e-6f);
    ggml_tensor * value = ggml_mul_mat(ctx0, layer.zenz_engram_value, memory);

    ggml_tensor * gain = ggml_sum_rows(ctx0, ggml_mul(ctx0, query, key));
    gain = ggml_scale(ctx0, gain, 1.0f / sqrtf(float(ZENZ_ENGRAM_DIM)));
    gain = ggml_scale(ctx0, ggml_sigmoid(ctx0, gain), 2.0f);

    return ggml_add(ctx0, cur, ggml_mul(ctx0, value, gain));
}

ggml_tensor * llama_model_zenz_hc4::graph::build_ffn_hc4(const llama_layer & layer, ggml_tensor * cur) const {
    if (!layer.ffn_gate_inp) {
        return ggml_mul_mat(ctx0, layer.ffn_down, ggml_swiglu(ctx0, ggml_mul_mat(ctx0, layer.ffn_gate_up, cur)));
    }

    // Top-1 MoE
    const int64_t n = cur->ne[1];
    cur = ggml_reshape_3d(ctx0, cur, n_embd, 1, n);

    ggml_tensor * scores = ggml_reshape_2d(ctx0, ggml_mul_mat(ctx0, layer.ffn_gate_inp, cur), n_expert, n);
    ggml_tensor * expert = ggml_reshape_2d(ctx0, ggml_argmax(ctx0, scores), 1, n);

    cur = ggml_mul_mat_id(ctx0, layer.ffn_gate_up_exps, cur, expert);
    cur = ggml_mul_mat_id(ctx0, layer.ffn_down_exps, ggml_swiglu(ctx0, cur), expert);

    return ggml_reshape_2d(ctx0, cur, n_embd, n);
}

llama_model_zenz_hc4::graph::graph(const llama_model & model, const llm_graph_params & params) : llm_graph_context(params) {
    const int64_t n_embd_head = hparams.n_embd_head_v();

    ggml_tensor * inpL = build_inp_embd(model.tok_embd);

    // 残差4本: [n_embd, 4, n_tokens]
    ggml_tensor * streams = ggml_repeat_4d(ctx0, ggml_reshape_3d(ctx0, inpL, n_embd, 1, n_tokens), n_embd, ZENZ_HC, n_tokens, 1);

    ggml_tensor * inp_pos     = build_inp_pos();
    auto        * inp_attn    = build_attn_inp_kv();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    for (int il = 0; il < n_layer; ++il) {
        const auto & layer = model.layers[il];

        ggml_tensor * write = nullptr;

        // self-attention
        ggml_tensor * cur = build_hc_read(streams, layer.hc_attn_router, layer.hc_attn_router_b, &write);
        if (layer.zenz_engram_tables[0]) {
            cur = build_engram(model, layer, cur);
            cb(cur, "engram_out", il);
        }
        cur = build_norm(cur, layer.attn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        auto [Qcur, Kcur, Vcur] = build_qkv(layer, cur, n_embd_head, n_head, n_head_kv, il);
        Qcur = build_rope(Qcur, inp_pos, il);
        Kcur = build_rope(Kcur, inp_pos, il);

        cur = build_attn(inp_attn, layer.wo, nullptr, Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, 1.0f / sqrtf(float(n_embd_head)), il);

        // 全トークンのK/Vを書いた後に、出力するトークンのみに絞る
        if (il == n_layer - 1 && inp_out_ids) {
            cur     = ggml_get_rows(ctx0, cur,   inp_out_ids);
            write   = ggml_get_rows(ctx0, write, inp_out_ids);
            streams = ggml_get_rows(ctx0, ggml_reshape_2d(ctx0, streams, ZENZ_HC * n_embd, n_tokens), inp_out_ids);
            streams = ggml_reshape_3d(ctx0, streams, n_embd, ZENZ_HC, streams->ne[1]);
        }
        streams = ggml_dsv4_hc_post(ctx0, cur, streams, write, nullptr);

        // feed-forward
        cur = build_hc_read(streams, layer.hc_ffn_router, layer.hc_ffn_router_b, &write);
        cur = build_norm(cur, layer.ffn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "ffn_norm", il);

        cur = build_ffn_hc4(layer, cur);
        cb(cur, "ffn_out", il);

        streams = ggml_dsv4_hc_post(ctx0, cur, streams, write, nullptr);
        cb(streams, "l_out", il);
    }

    // 残差4本の平均
    ggml_tensor * cur = ggml_sum_rows(ctx0, ggml_cont(ctx0, ggml_permute(ctx0, streams, 1, 0, 2, 3)));
    cur = ggml_scale(ctx0, ggml_reshape_2d(ctx0, cur, n_embd, streams->ne[2]), 1.0f / float(ZENZ_HC));

    cur = build_norm(cur, model.output_norm, nullptr, LLM_NORM_RMS, -1);
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = build_lora_mm(model.output, cur);
    cb(cur, "result_output", -1);
    res->t_logits = cur;

    ggml_build_forward_expand(gf, cur);
}
