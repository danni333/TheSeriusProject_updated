#include <gtest/gtest.h>

#include <cmath>
#include <vector>

#include "vision/patch_embed.h"
#include "vision/vision_encoder.h"
#include "audio/mel.h"
#include "audio/audio_encoder.h"
#include "multimodal/cross_attention.h"
#include "multimodal/input_builder.h"
#include "tensor/tensor.h"

using serius::core::Tensor;
using serius::core::autograd::Node;
using serius::vision::PatchEmbed;
using serius::vision::VisionEncoder;
using serius::vision::VisionConfig;
using serius::vision::preprocess_image;
using serius::audio::MelConfig;
using serius::audio::compute_mel;
using serius::audio::AudioEncoder;
using serius::audio::AudioEncoderConfig;
using serius::multimodal::EncoderSelfAttention;
using serius::multimodal::CrossAttention;
using serius::multimodal::MultimodalInputBuilder;
using serius::multimodal::concat_sequence;
using serius::multimodal::concat_sequence;

TEST(Vision, PreprocessImageResizeAndNormalize)
{
    // Immagine quadrata 64x64 a 1 canale, valori in [0,255]
    Tensor img({64, 64});
    for (size_t i = 0; i < img.size(); ++i) {
        img[i] = 128.0f;
    }

    Tensor chw = preprocess_image(img, 32, 32);
    ASSERT_EQ(chw.ndim(), 3u);
    ASSERT_EQ(chw.shape()[0], 3u);
    ASSERT_EQ(chw.shape()[1], 32u);
    ASSERT_EQ(chw.shape()[2], 32u);

    // Constant input must produce constant output per channel: 128 -> /255
    // -> (x - CLIP_mean[c]) / CLIP_std[c]. Verify the actual normalized
    // values, not just the shape — a broken resize/normalize would pass
    // the old shape-only check.
    const float v = 128.0f / 255.0f;
    const float mean[3] = {0.48145466f, 0.4578275f, 0.40821073f};
    const float std_[3] = {0.26862954f, 0.26130258f, 0.27577711f};
    for (size_t c = 0; c < 3; ++c) {
        const float expected = (v - mean[c]) / std_[c];
        for (size_t y = 0; y < 32; ++y) {
            for (size_t x = 0; x < 32; ++x) {
                EXPECT_NEAR(chw.at(c, y, x), expected, 1e-5f)
                    << "c=" << c << " y=" << y << " x=" << x;
            }
        }
    }
}

TEST(Vision, PatchEmbedShape)
{
    PatchEmbed pe(16, 64);
    // Immagine 64x64 -> 4x4 = 16 patch, patch_dim = 16*16*3 = 768
    Tensor img({3, 64, 64});
    img.fill(0.5f);

    Node *out = pe.forward(img);
    ASSERT_NE(out, nullptr);
    ASSERT_EQ(out->data.ndim(), 2u);
    EXPECT_EQ(out->data.shape()[0], 16u);
    EXPECT_EQ(out->data.shape()[1], 64u);

    // PatchEmbed is a plain matmul with NO positional encoding: identical
    // input patches must give bitwise-identical output rows. If someone
    // adds pos-embed or breaks patch extraction ordering, this fails.
    for (size_t p = 1; p < 16; ++p) {
        for (size_t d = 0; d < 64; ++d) {
            EXPECT_FLOAT_EQ(out->data.at(p, d), out->data.at(0, d))
                << "patch row " << p << " differs at dim " << d;
        }
    }
    delete out;
}

TEST(Vision, PatchExtractCorrectCount)
{
    Tensor img({3, 32, 32});
    // Distinct value per (c,y,x): img = c*1000 + y*10 + x/10 keeps values
    // unique and ordered so patch contents can be verified element-wise.
    for (size_t c = 0; c < 3; ++c)
        for (size_t y = 0; y < 32; ++y)
            for (size_t x = 0; x < 32; ++x)
                img.at(c, y, x) = static_cast<float>(c * 10000 + y * 100 + x);
    Tensor patches = serius::vision::extract_patches(img, 8);
    // 32/8 = 4 per lato -> 16 patch, patch_dim = 8*8*3 = 192
    ASSERT_EQ(patches.ndim(), 2u);
    EXPECT_EQ(patches.shape()[0], 16u);
    EXPECT_EQ(patches.shape()[1], 192u);

    // Verify the flattening order (c outer: 64 elems per channel, then row,
    // then col) and patch grid position on sentinel elements.
    EXPECT_FLOAT_EQ(patches.at(0, 0), img.at(0, 0, 0));          // patch(0,0) first elem
    EXPECT_FLOAT_EQ(patches.at(0, 63), img.at(0, 7, 7));         // c=0 block last elem
    EXPECT_FLOAT_EQ(patches.at(0, 64), img.at(1, 0, 0));         // c=1 block first elem
    EXPECT_FLOAT_EQ(patches.at(0, 191), img.at(2, 7, 7));        // c=2 block last elem
    EXPECT_FLOAT_EQ(patches.at(1, 0), img.at(0, 0, 8));          // patch(0,1): x offset 8
    EXPECT_FLOAT_EQ(patches.at(15, 0), img.at(0, 24, 24));       // patch(3,3) first elem
    EXPECT_FLOAT_EQ(patches.at(15, 191), img.at(2, 31, 31));     // patch(3,3) last elem
}

TEST(Vision, VisionEncoderOutputShape)
{
    VisionConfig cfg;
    cfg.image_size = 64;
    cfg.patch_size = 16;
    cfg.d_vision = 64;
    cfg.n_layers = 1;
    cfg.n_heads = 4;
    cfg.d_ff = 128;
    cfg.d_model = 64;

    VisionEncoder enc(cfg);
    EXPECT_EQ(enc.num_patches(), 16u);

    Tensor img({3, 64, 64});
    img.fill(0.5f);
    Tensor tokens = enc.encode(img);
    ASSERT_EQ(tokens.ndim(), 2u);
    EXPECT_EQ(tokens.shape()[0], 16u);
    EXPECT_EQ(tokens.shape()[1], 64u);
}

TEST(Vision, VisionEncoderNodeForward)
{
    VisionConfig cfg;
    cfg.image_size = 64;
    cfg.patch_size = 16;
    cfg.d_vision = 64;
    cfg.n_layers = 1;
    cfg.n_heads = 4;
    cfg.d_ff = 128;
    cfg.d_model = 64;

    VisionEncoder enc(cfg);
    Tensor patch_tokens({16, 64});
    patch_tokens.fill(0.1f);
    Node input{std::move(patch_tokens), false};
    Node *out = enc.forward(&input);
    ASSERT_NE(out, nullptr);
    EXPECT_EQ(out->data.shape()[0], 16u);
    EXPECT_EQ(out->data.shape()[1], 64u);
    delete out;
}

TEST(Audio, MelSpectrogramShape)
{
    MelConfig cfg;
    cfg.sample_rate = 16000;
    cfg.n_fft = 400;
    cfg.hop_length = 160;
    cfg.n_mels = 80;

    // 1 secondo di audio a 16kHz: n_frames = 1 + (16000-400)/160 = 98
    std::vector<float> pcm(16000, 0.01f);
    Tensor mel = compute_mel(pcm, cfg);
    ASSERT_EQ(mel.ndim(), 2u);
    EXPECT_EQ(mel.shape()[0], 80u);
    EXPECT_EQ(mel.shape()[1], 98u);

    // Constant PCM -> every STFT frame sees the same windowed signal, so all
    // mel frames must be identical; every value must be finite.
    for (size_t m = 0; m < mel.shape()[0]; ++m) {
        for (size_t t = 0; t < mel.shape()[1]; ++t) {
            const float v = mel.at(m, t);
            EXPECT_TRUE(std::isfinite(v)) << "m=" << m << " t=" << t;
            if (t > 0) {
                EXPECT_FLOAT_EQ(v, mel.at(m, 0)) << "frame drift at m=" << m << " t=" << t;
            }
        }
    }
}

TEST(Audio, MelFilterbankShape)
{
    MelConfig cfg;
    cfg.n_mels = 40;
    cfg.n_fft = 400;
    cfg.sample_rate = 16000;
    Tensor fb = serius::audio::create_mel_filterbank(cfg);
    ASSERT_EQ(fb.ndim(), 2u);
    EXPECT_EQ(fb.shape()[0], 40u);
    EXPECT_EQ(fb.shape()[1], 201u);
}

TEST(Audio, AudioEncoderOutputShape)
{
    AudioEncoderConfig cfg;
    cfg.mel.sample_rate = 16000;
    cfg.mel.n_fft = 400;
    cfg.mel.hop_length = 160;
    cfg.mel.n_mels = 80;
    cfg.d_audio = 64;
    cfg.n_layers = 1;
    cfg.n_heads = 4;
    cfg.d_ff = 128;
    cfg.d_model = 64;

    AudioEncoder enc(cfg);
    std::vector<float> pcm(16000, 0.01f);
    Tensor tokens = enc.encode(pcm);
    ASSERT_EQ(tokens.ndim(), 2u);
    EXPECT_EQ(tokens.shape()[1], 64u);
    EXPECT_GT(tokens.shape()[0], 0u);
}

TEST(Multimodal, EncoderSelfAttention)
{
    EncoderSelfAttention attn(64, 4);
    Tensor input({8, 64});
    input.fill(0.1f);
    Node node(std::move(input), false);
    Node *out = attn.forward(&node);
    ASSERT_NE(out, nullptr);
    EXPECT_EQ(out->data.shape()[0], 8u);
    EXPECT_EQ(out->data.shape()[1], 64u);
    delete out;
}

TEST(Multimodal, CrossAttention)
{
    CrossAttention xattn(64, 4);
    Tensor text_hidden({5, 64});
    text_hidden.fill(0.2f);
    Tensor context({16, 64});
    context.fill(0.1f);
    Node text(std::move(text_hidden), false);
    Node ctx(std::move(context), false);
    Node *out = xattn.forward(&text, &ctx);
    ASSERT_NE(out, nullptr);
    EXPECT_EQ(out->data.shape()[0], 5u);
    EXPECT_EQ(out->data.shape()[1], 64u);
    delete out;
}

TEST(Multimodal, ConcatSequence)
{
    Tensor a({3, 4});
    a.fill(1.0f);
    Tensor b({2, 4});
    b.fill(2.0f);
    Tensor c({5, 4});
    c.fill(3.0f);

    Tensor out = concat_sequence({a, b, c});
    ASSERT_EQ(out.ndim(), 2u);
    EXPECT_EQ(out.shape()[0], 10u);
    EXPECT_EQ(out.shape()[1], 4u);
    // Verify EVERY element, not just 3 sentinels: rows 0-2 -> 1.0,
    // rows 3-4 -> 2.0, rows 5-9 -> 3.0.
    for (size_t r = 0; r < 10; ++r) {
        const float want = r < 3 ? 1.0f : (r < 5 ? 2.0f : 3.0f);
        for (size_t d = 0; d < 4; ++d) {
            EXPECT_FLOAT_EQ(out.at(r, d), want) << "row " << r << " col " << d;
        }
    }
}

TEST(Multimodal, InputBuilderBuild)
{
    // Simula i token speciali di input_builder e verifica concat_sequence.
    Tensor img_start({1, 64});
    img_start.fill(0.9f);
    Tensor visual({9, 64});
    visual.fill(0.7f);
    Tensor img_end({1, 64});
    img_end.fill(0.9f);
    Tensor text_embeds({4, 64});
    text_embeds.fill(0.5f);

    Tensor out = concat_sequence({img_start, visual, img_end, text_embeds});
    ASSERT_EQ(out.shape()[0], 15u);
    ASSERT_EQ(out.shape()[1], 64u);
    // Full-content check: row 0 -> 0.9, rows 1-9 -> 0.7, row 10 -> 0.9,
    // rows 11-14 -> 0.5.
    for (size_t r = 0; r < 15; ++r) {
        const float want = (r == 0 || r == 10) ? 0.9f : (r < 10 ? 0.7f : 0.5f);
        for (size_t d = 0; d < 64; ++d) {
            EXPECT_FLOAT_EQ(out.at(r, d), want) << "row " << r << " col " << d;
        }
    }
}
